#!/usr/bin/env python3
"""Replay the OGBench actions logged in a setup 2 run, without any model, then check that the stack survives.

A fresh two-cube scene is built from the episodes named in the run JSON and the logged actions are applied one by one.
Every state is compared with the log (the logged actions alone must reproduce the run). The gripper then rises straight
up with its fingers open, the scene settles, and the positions of both cubes are measured: the run itself ends with the
gripper still around the top cube, so "finished" does not show that the stack stands once the gripper has left.

    MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/replay_run.py <run>.json    (from the test 9 folder)

Writes <run>_replay.log and <run>_replay_frames/ next to the run JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from stack_two_cubes import DATASET, STACK_TOL_XY_M, STACK_TOL_Z_M, CUBE_SIDE_M, load_episode, make_env2, set_state2, sim_row


def main():
    path = Path(sys.argv[1]).resolve()
    run = json.loads(path.read_text())
    log_path = path.with_name(path.stem + "_replay.log")
    frames = path.with_name(path.stem + "_replay_frames")
    frames.mkdir(exist_ok=True)
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")

    from PIL import Image

    src = run["source"]
    env = make_env2()
    set_state2(env, load_episode(DATASET, src["episode_arm_cube1_target"], 0, 0, with_pixels=False),
               load_episode(DATASET, src["episode_cube2"], 0, 0, with_pixels=False))
    states = run["states"]
    worst = 0.0
    for t, s in enumerate(states[:-1]):
        env.step(np.array(s["action"]["values"]))
        row, nxt = sim_row(env), states[t + 1]
        worst = max(worst, 1000 * float(np.linalg.norm(np.asarray(row["proprio_effector_pos"]) - nxt["gripper"]["position_xyz"])),
                    1000 * float(np.linalg.norm(np.asarray(row["privileged_block_0_pos"]) - nxt["cubes"]["1"]["cube"]["position_xyz"])),
                    1000 * float(np.linalg.norm(np.asarray(row["privileged_block_1_pos"]) - nxt["cubes"]["2"]["cube"]["position_xyz"])))
    log(f"{path.name}: replayed {len(states) - 1} logged actions; largest difference with the log {worst:.3f} mm")

    def report(tag: str) -> None:
        r = sim_row(env)
        c1, c2, g = (np.asarray(r[k], dtype=float) for k in ("privileged_block_0_pos", "privileged_block_1_pos", "proprio_effector_pos"))
        target = np.asarray(states[-1]["cubes"]["1"]["target"]["position_xyz"], dtype=float)
        side, height = float(np.hypot(*(c2 - c1)[:2])), float(c2[2] - c1[2])
        stacked = side <= STACK_TOL_XY_M and abs(height - CUBE_SIDE_M) <= STACK_TOL_Z_M
        log(f"  {tag}: gripper z {100 * g[2]:.1f} cm; cube 1 {np.round(100 * c1, 2).tolist()} cm, {100 * np.linalg.norm(c1 - target):.2f} cm from the target; "
            f"cube 2 {np.round(100 * c2, 2).tolist()} cm, {100 * side:.2f} cm sideways of cube 1, {100 * height:.2f} cm above it; stacked: {stacked}")
        Image.fromarray(env.render()).save(frames / f"{tag}.png")

    report("end_of_run")
    for _ in range(4):               # let the fingers finish opening
        env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0]))
    for _ in range(12):              # straight up, fingers open
        env.step(np.array([0.0, 0.0, 1.0, 0.0, -1.0]))
    report("gripper_lifted")
    for _ in range(40):              # 2 s of settling, no command
        env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0]))
    report("after_settling")
    log(f"frames in {frames.name}/")
    log_file.close()


if __name__ == "__main__":
    main()
