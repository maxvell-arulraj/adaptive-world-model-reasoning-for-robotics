"""The trajectories of round 8: those of round 7 (round 3 rollouts, round 5 and round 7 variants) plus round 8 runs.

Every round 8 manifest states its ``purpose``: ``dataset`` runs may enter a dataset; ``setup_check`` runs (the two-cube
setups of the held-out set, tried on training scenes) never do, and are returned only with ``include_setup_check``.
Round 8 sources carry the manifest name ``r8_<name>`` so that their ids never meet round 7 ids. The held-out splits
(``heldout_synth``, ``heldout_final``) are returned only when asked for by name.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
import sources_v7 as sv7  # noqa: E402

R8_RUNS = HERE / "runs"
MANIFESTS = HERE / "manifest"
SPLIT_MAP_NAME = sv7.SPLIT_MAP_NAME
HELD_OUT_SPLITS = ("heldout_synth", "heldout_final")
Source, load, describe, load_split_map = sv7.Source, sv7.load, sv7.describe, sv7.load_split_map


def purpose(manifest: str) -> str:
    p = MANIFESTS / f"manifest_{manifest}.json"
    return json.loads(p.read_text()).get("purpose", "dataset") if p.exists() else "dataset"


def all_r8_manifests() -> list[str]:
    return sorted(p.name for p in R8_RUNS.glob("*") if p.is_dir()) if R8_RUNS.exists() else []


def sources(splits: list[str], r7_manifests: list[str] | None = None, r8_manifests: list[str] | None = None,
            include_setup_check: bool = False) -> list:
    """Rounds 3, 5 and 7 in the development or test splits asked for, then the round 8 runs of the given splits."""
    out = sv7.sources([s for s in splits if s not in HELD_OUT_SPLITS], r7_manifests) if any(s not in HELD_OUT_SPLITS for s in splits) else []
    for m in all_r8_manifests() if r8_manifests is None else r8_manifests:
        if purpose(m) == "setup_check" and not include_setup_check:
            continue
        for s in splits:
            out += [sv7.Source(p, f"r8_{m}", 8) for p in sorted((R8_RUNS / m / s).glob("*/*.json"))]
    return out
