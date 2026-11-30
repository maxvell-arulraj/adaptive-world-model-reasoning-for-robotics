#!/usr/bin/env python3
"""Relabel the stored states of the round 9 runs with the expert, one file per split of ``split_v9``.

The runs and ``splits/split_v9.json`` are read (never edited) in ``experiments/5.router-confidence-network/
10.training-round-9/`` (``common.ROUND9``). The runs are not tracked in the repository: ``generate_v9.py`` of that
round recreates them from the tracked manifests.

The round 9 runs (``runs/night1`` to ``night6``, 570 single-cube runs) were driven by the rule
policy and the setup scripts up to the hand-over, then by the router. Their executed actions are therefore not expert
actions and are never used as labels. Their states are kept: every stored step holds the perception dict the raw
observation is read from, so the expert labels it without any simulation. The executed action and its source (router,
setup, injection, settling) are stored next to the label.

The split of a run is the split of its scene in ``split_v9`` (not the folder the run was generated in). Only counts are
printed, for every split.

Output: ``round9/<split>.npz`` and ``round9/<split>_runs.json``, same format as ``generate.py``.

    <test 9 venv>/bin/python model-continuous-policy-network/relabel_round9.py
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

import common as c


def source_code(source: str) -> int:
    head = source.split(":")[0].split(" ")[0]
    return c.SOURCES["r9_settle" if head.startswith("settle") else f"r9_{head}"]


def main() -> None:
    split_v9 = json.loads((c.ROUND9 / "splits" / "split_v9.json").read_text())["episode_split"]
    out_dir = c.HERE / "round9"
    out_dir.mkdir(exist_ok=True)
    keys = ("raw", "other_cube", "expert", "executed", "source", "cube", "run", "step")
    parts = {s: {k: [] for k in keys} for s in ("train", "val", "test")}
    runs = {s: [] for s in parts}
    skipped = Counter()
    for path in sorted((c.ROUND9 / "runs").glob("night*/*/*/*.json")):
        if (path.parent / ".partial").exists():
            skipped["partial"] += 1
            continue
        d = json.loads(path.read_text())
        split = split_v9.get(str(d["episodes"][0]))
        if d["scene"] != "single" or split not in parts:
            skipped["not a single-cube development scene"] += 1
            continue
        states = [s for s in d["states"] if "action" in s]
        raw = np.array([c.raw_from_record(s) for s in states])
        p, idx = parts[split], len(runs[split])
        p["raw"].append(raw.astype(np.float32))
        p["other_cube"].append(np.full((len(states), 3), np.nan, dtype=np.float32))
        p["expert"].append(np.array([c.expert_action(r)[0] for r in raw], dtype=np.float32))
        p["executed"].append(np.array([s["action"]["values"] for s in states], dtype=np.float32))
        p["source"].append(np.array([source_code(s["action"]["source"]) for s in states], dtype=np.int8))
        p["cube"].append(np.ones(len(states), dtype=np.int8))
        p["run"].append(np.full(len(states), idx, dtype=np.int32))
        p["step"].append(np.array([s["step"] for s in states], dtype=np.int16))
        summ, spec = d["summary"], d["spec"]
        runs[split].append({"id": d["id"], "set": split, "kind": "single", "episodes": d["episodes"], "origin": "round9", "family": spec["family"],
                            "level": spec["level"], "batch": path.parts[-4], "stop": summ["stop_reason"], "steps": len(states),
                            "handover_step": summ["handover_step"], "router_steps": summ["router_steps"], "stable_success": summ["stable_success"]})
    for split, p in parts.items():
        np.savez_compressed(out_dir / f"{split}.npz", **{k: np.concatenate(v) for k, v in p.items()},
                            raw_fields=np.array(c.RAW_FIELDS), action_fields=np.array(c.ACTION_FIELDS))
        (out_dir / f"{split}_runs.json").write_text(json.dumps({"set": split, "sources": c.SOURCES, "runs": runs[split], "failed": []}, indent=1))
        print(f"{split}: {len(runs[split])} runs, {sum(r['steps'] for r in runs[split])} rows, "
              f"{len({r['episodes'][0] for r in runs[split]})} scenes")
    print(f"skipped: {dict(skipped)}")


if __name__ == "__main__":
    main()
