#!/usr/bin/env python3
"""Build a round 7 dataset: ``build_dataset_v6.py`` of round 6, run unchanged on the round 7 sources.

The row construction, the label columns, the mechanism roles, the usable rows (problematic and acceptable windows of
the chosen mechanisms) and the full step sequences are those of round 6; only the list of trajectories (round 3,
round 5 and round 7 variants, ``sources_v7``) and the output folder (this one) differ. Same arguments as round 6
(``--r6-manifests`` is ignored; ``--r7-manifests`` names the round 7 manifests, default all generated):

    .venv/bin/python 8.training-round-7/build_dataset_v7.py --name v7_grasp --mechanisms grasp_retry --splits train val
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import build_dataset_v6 as bd6  # noqa: E402
import sources_v7 as sv  # noqa: E402


def main() -> None:
    r7 = None
    if "--r7-manifests" in sys.argv:
        k = sys.argv.index("--r7-manifests")
        j = next((i for i in range(k + 1, len(sys.argv)) if sys.argv[i].startswith("--")), len(sys.argv))
        r7, sys.argv = sys.argv[k + 1: j], sys.argv[:k] + sys.argv[j:]
    shim = types.SimpleNamespace(sources=lambda splits, r6_manifests=None: sv.sources(splits, r7), load=sv.load, describe=sv.describe,
                                 load_split_map=sv.load_split_map)
    bd6.sv, bd6.HERE = shim, HERE          # round 7 trajectories in, round 7 folder out; everything else is round 6
    bd6.main()


if __name__ == "__main__":
    main()
