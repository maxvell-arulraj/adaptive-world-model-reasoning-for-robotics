"""The trajectories of round 9: those of round 8 (round 3 rollouts, round 5, 7 and 8 runs) plus round 9 runs.

Round 9 sources carry the manifest name ``r9_<name>`` (round 8 ones keep ``r8_<name>``), so that ids of different
rounds never meet. As in round 8, the held-out splits (``heldout_synth``, ``heldout_final``) are returned only when
asked for by name, and ``setup_check`` runs only with ``include_setup_check``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "9.training-round-8"))
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
import sources_v8 as sv8  # noqa: E402

R9_RUNS = HERE / "runs"
MANIFESTS = HERE / "manifest"
SPLIT_MAP_NAME = sv8.SPLIT_MAP_NAME
HELD_OUT_SPLITS = sv8.HELD_OUT_SPLITS
Source, load, describe, load_split_map = sv8.Source, sv8.load, sv8.describe, sv8.load_split_map


def purpose(manifest: str) -> str:
    """Purpose of a round 8 (``r8_<name>``) or round 9 (``r9_<name>``) manifest."""
    rnd, name = manifest[:3], manifest[3:]
    p = (MANIFESTS if rnd == "r9_" else sv8.MANIFESTS) / f"manifest_{name}.json"
    return json.loads(p.read_text()).get("purpose", "dataset") if p.exists() else "dataset"


def all_r9_manifests() -> list[str]:
    return sorted(p.name for p in R9_RUNS.glob("*") if p.is_dir()) if R9_RUNS.exists() else []


def sources(splits: list[str], include_setup_check: bool = False) -> list:
    """Rounds 3 to 8 in the splits asked for, then the round 9 runs of those splits."""
    out = sv8.sources(splits, include_setup_check=include_setup_check)
    for m in all_r9_manifests():
        if purpose(f"r9_{m}") == "setup_check" and not include_setup_check:
            continue
        for s in splits:
            out += [sv8.Source(p, f"r9_{m}", 9) for p in sorted((R9_RUNS / m / s).glob("*/*.json"))]
    return out
