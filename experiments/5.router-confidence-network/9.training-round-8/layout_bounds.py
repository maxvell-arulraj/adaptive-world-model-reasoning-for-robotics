#!/usr/bin/env python3
"""The start positions of the dataset episodes: cube, target and gripper, for the synthetic two-cube layouts.

Reads the first state of every episode with stored expert records (0 to 130) and writes ``layout/bounds.json``: the
per-episode start positions, the box that holds the cube and target start positions of the episodes 0 to 97 (the
round 6 development and test pools), and the distances between cube, target and gripper found in the two-cube scenes
of those pools (pairs of episodes). ``make_manifest_v8.py`` draws the synthetic layouts inside that box, so every
position stays where the dataset placed cubes, while the arrangement is new. Runs in the router-test venv:

    <test 9 venv>/bin/python 9.training-round-8/layout_bounds.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
import rollout_loop as rl  # noqa: E402  (installs the paths of the router tests)
from check_simulator import DATASET, load_episode  # noqa: E402


def main() -> None:
    starts = {}
    for e in range(131):
        d = load_episode(DATASET, e, 0, 0, with_pixels=False)
        cube = [float(v) for v in np.asarray(d["privileged_block_0_pos"][0]).reshape(-1)]
        target = [float(v) for v in np.asarray(d["privileged_target_block_pos"][0]).reshape(-1)]
        grip = [float(v) for v in np.asarray(d["proprio_effector_pos"][0]).reshape(-1)]
        starts[e] = {"cube": cube, "target": target, "gripper": grip}
    dev = [starts[e] for e in range(98)]
    xy = np.array([s["cube"][:2] for s in dev] + [s["target"][:2] for s in dev])
    box = {"x": [float(xy[:, 0].min()), float(xy[:, 0].max())], "y": [float(xy[:, 1].min()), float(xy[:, 1].max())]}
    dist = {"cube1_target": [], "cube2_target": [], "cube1_cube2": []}
    for a, b in itertools.permutations(range(98), 2):
        c1, c2, t = np.array(starts[a]["cube"][:2]), np.array(starts[b]["cube"][:2]), np.array(starts[a]["target"][:2])
        dist["cube1_target"].append(float(np.linalg.norm(c1 - t)))
        dist["cube2_target"].append(float(np.linalg.norm(c2 - t)))
        dist["cube1_cube2"].append(float(np.linalg.norm(c1 - c2)))
    pct = {k: {q: round(float(np.percentile(v, q)), 4) for q in (1, 5, 25, 50, 75, 95, 99)} for k, v in dist.items()}
    out = {"box_xy_m": box, "pair_distances_m": pct, "cube_z_m": float(np.median([s["cube"][2] for s in dev])), "starts": starts}
    (HERE / "layout").mkdir(exist_ok=True)
    (HERE / "layout" / "bounds.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"box_xy_m": box, "pair_distances_m": pct, "gripper_start_98_100": {e: starts[e]["gripper"] for e in (98, 99, 100)}}, indent=1))


if __name__ == "__main__":
    main()
