"""The trajectories of round 6: the augmented round 5 dataset (round 3 rollouts and round 5 variants) and round 6 variants.

Without a split map every source keeps the split fixed before it was generated; with the round 6 map
(``splits/split_v6.json``, ``assign_splits.py``) every trajectory follows its episodes. Round 3 rollouts driven by the rule policy hold no router
window and are left out, as are variants whose setup did not reach the hand-over (the selection of
``build_dataset_v5.py``). Nothing is written to the folders read here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
NET = HERE.parent
R3_RUNS = NET / "4.training-round-3" / "runs"
R5_RUNS = NET / "6.training-round-5" / "runs"
R6_RUNS = HERE / "runs"
R5_MANIFESTS = ["pilot", "pilot2", "batch1a", "batch1b", "batch2"]      # the manifests of dataset_v5b2
SPLITS = ["train", "val", "test", "final"]


@dataclass
class Source:
    path: Path
    manifest: str          # round3 | a round 5 manifest | a round 6 manifest
    round: int             # 3, 5 or 6


def sources(splits: list[str], round3: bool = True, r5_manifests: list[str] | None = None, r6_manifests: list[str] | None = None) -> list[Source]:
    out = []
    for s in splits:
        if round3:
            out += [Source(p, "round3", 3) for p in sorted((R3_RUNS / s).glob("*/*.json"))]
        for m in R5_MANIFESTS if r5_manifests is None else r5_manifests:
            out += [Source(p, m, 5) for p in sorted((R5_RUNS / m / s).glob("*/*.json"))]
        for m in r6_manifests or []:
            out += [Source(p, m, 6) for p in sorted((R6_RUNS / m / s).glob("*/*.json"))]
    return out


def load_split_map(name: str | None) -> dict | None:
    """Episode -> split of a round 6 split file (``splits/<name>.json``); None keeps the split stored in each run."""
    if not name:
        return None
    d = json.loads((HERE / "splits" / f"{name}.json").read_text())
    return {int(k): v for k, v in d["episode_split"].items()}


def split_of(episodes: list[int], old_split: str, split_map: dict | None) -> str | None:
    """The split of a trajectory: the stored one without a map; with a map, the common split of its episodes, None when
    they fall in different splits (the run is left out). Episodes outside the map (final pool) keep the stored split."""
    if split_map is None:
        return old_split
    s = {split_map.get(e, old_split) for e in episodes}
    return s.pop() if len(s) == 1 else None


def load(src: Source) -> dict | None:
    """The stored trajectory, or None when it holds no router window by construction."""
    run = json.loads(src.path.read_text())
    if src.manifest == "round3":
        return run if run["driver"] == "router" else None
    return run if run["summary"]["setup_valid"] else None


def describe(run: dict, src: Source, split_map: dict | None = None) -> dict:
    """Identifiers of one trajectory: id as in the datasets, split, origin, generator family, and the source-family key.

    ``split`` is the round 6 split when a split map is given (None: the run is left out), else the stored split;
    ``split_stored`` is the split written in the run (round 3 or round 5 pools). The source family of a variant is its
    template family (``family_id``: one mechanism bound to the episodes of one template; the id keeps the name of the
    split it was generated for). A round 3 rollout has no template family; its source key is its episode set, so
    several round 3 rollouts on the same episodes count as one source.
    """
    spec = run["spec"]
    split = split_of(spec["episodes"], spec["split"], split_map)
    if src.manifest == "round3":
        return {"id": run["id"], "split": split, "split_stored": spec["split"], "origin": "source_round3", "manifest": "round3",
                "generator": "round3:" + spec.get("plan_name", "control"), "source_family": "round3:" + "-".join(str(e) for e in spec["episodes"]),
                "episodes": spec["episodes"], "kind": run["scene"]}
    return {"id": f"{src.manifest}/{run['id']}", "split": split, "split_stored": spec["split"], "origin": spec["origin"], "manifest": src.manifest,
            "generator": spec["family"], "source_family": spec["family_id"], "episodes": spec["episodes"], "kind": run["scene"]}
