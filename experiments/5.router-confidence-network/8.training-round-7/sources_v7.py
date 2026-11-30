"""The trajectories of round 7: those of round 6 (round 3 rollouts, round 5 variants) plus the round 7 grasp variants.

The split of every trajectory is the scene-level split of round 6 (``7.training-round-6/splits/split_v6.json``): round
7 variants are generated on scenes of that split and carry it. Round 6 modules are imported, not edited.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import sources_v6 as sv6  # noqa: E402

R7_RUNS = HERE / "runs"
SPLIT_MAP_NAME = "split_v6"
Source, load, describe, load_split_map = sv6.Source, sv6.load, sv6.describe, sv6.load_split_map


def r7_manifests() -> list[str]:
    return sorted(p.name for p in R7_RUNS.glob("*") if p.is_dir()) if R7_RUNS.exists() else []


def sources(splits: list[str], manifests: list[str] | None = None) -> list[sv6.Source]:
    """Round 3 and round 5 trajectories stored in the given splits, then the round 7 variants of the given manifests."""
    out = sv6.sources(splits)
    for m in r7_manifests() if manifests is None else manifests:
        for s in splits:
            out += [sv6.Source(p, m, 7) for p in sorted((R7_RUNS / m / s).glob("*/*.json"))]
    return out


def split_episodes(split_map: dict) -> dict:
    """Episodes of each round 6 split (train, val, test)."""
    out = {}
    for e, s in split_map.items():
        out.setdefault(s, []).append(e)
    return {s: sorted(v) for s, v in out.items()}
