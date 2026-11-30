#!/usr/bin/env python3
"""Diagnostic of the world-model branch alone: the upstream LeWM protocol on starts where the cube has to move.

In the 10 starts of the upstream evaluation, 4 are already inside the success ball (the cube does not move between
the start and the goal frame). This script draws ``--n`` dataset starts (``--seed``) whose cube moves at least
``--min-move`` metres between the start row and the goal row 25 steps later (a grasp, a lift or a carry has to happen),
and runs the protocol of ``tests/test_world_model.py`` on each, one simulator at a time: goal = the dataset frame 25
steps later, budget 50 steps, plans of 5 blocks executed in full, success = cube within 4 cm of the goal cube position.
The zero-action baseline is 0 by construction. Both CEM variants can be run (``--action-box``).

Output: ``tests/results/planner_hard_starts_<variant>.json`` and one line per start.

    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python tests/planner_hard_starts.py --action-box
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from adaptive_wm import paths  # noqa: E402
from adaptive_wm.cem import CEMSolver  # noqa: E402
from adaptive_wm.world_model import FRAMESKIP, LeWorldModel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--min-move", type=float, default=0.04)
    parser.add_argument("--action-box", action="store_true")
    parser.add_argument("--cem-seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--topk", type=int, default=30)
    args = parser.parse_args()
    t0 = time.perf_counter()
    paths.add_paths(router=True)
    import check_simulator as cs
    import mujoco

    wm = LeWorldModel(device="cuda")
    low = np.tile((-1.0 - wm.normalizer.mean) / wm.normalizer.std, FRAMESKIP) if args.action_box else None
    high = np.tile((1.0 - wm.normalizer.mean) / wm.normalizer.std, FRAMESKIP) if args.action_box else None
    solver = CEMSolver(wm, horizon=5, action_dim=wm.action_block_dim, num_samples=args.samples, n_steps=args.iterations, topk=args.topk,
                       device=wm.device, seed=args.cem_seed, action_low=low, action_high=high)
    rng = np.random.default_rng(args.seed)
    with h5py.File(paths.DATASET, "r") as f:
        ep_len, ep_off = f["ep_len"][:], f["ep_offset"][:]
        cube = f["privileged_block_0_pos"]
        starts = []
        while len(starts) < args.n:
            ep = int(rng.integers(len(ep_len)))
            t = int(rng.integers(0, ep_len[ep] - 26))
            a, b = cube[int(ep_off[ep]) + t], cube[int(ep_off[ep]) + t + 25]
            if np.linalg.norm(np.asarray(b) - np.asarray(a)) >= args.min_move:
                starts.append((ep, t))
    results = []
    for k, (ep, t) in enumerate(starts):
        data = cs.load_episode(paths.DATASET, ep, t, t + 25, with_pixels=True)
        env = cs.make_env()
        cs.set_state(env, data, 0)
        goal_cube = np.asarray(data["privileged_block_0_pos"][25], float)
        env._data.mocap_pos[env._cube_target_mocap_ids[0]] = goal_cube
        mujoco.mj_forward(env._model, env._data)
        gx = wm.preprocess(data["pixels"][25][None])
        done, steps, plan_s = False, 0, []
        for _ in range(2):
            px = wm.preprocess(env.render(camera="front_pixels")[None])
            info = {"pixels": px.view(1, 1, *px.shape[1:]), "goal": gx.view(1, 1, *gx.shape[1:]), "action": torch.zeros(1, 1, wm.action_block_dim, device=wm.device)}
            out = solver.solve(info)
            plan_s.append(out["seconds"])
            for a in np.clip(wm.normalizer.from_blocks(out["actions"][0].numpy()), -1, 1):
                env.step(a)
                steps += 1
                if np.linalg.norm(np.asarray(env._data.joint("object_joint_0").qpos[:3]) - goal_cube) <= 0.04:
                    done = True
                    break
            if done:
                break
        dist = float(np.linalg.norm(np.asarray(env._data.joint("object_joint_0").qpos[:3]) - goal_cube))
        move = float(np.linalg.norm(np.asarray(data["privileged_block_0_pos"][25]) - np.asarray(data["privileged_block_0_pos"][0])))
        held_at_goal = bool(np.asarray(data["privileged_block_0_pos"][25])[2] > 0.03)
        results.append({"episode": ep, "start": t, "cube_move_m": round(move, 4), "goal_cube_lifted": held_at_goal, "success": done, "steps": steps,
                        "final_cube_distance_m": round(dist, 4), "plan_seconds": [round(x, 2) for x in plan_s]})
        print(f"{k + 1:>2}/{len(starts)} episode {ep} start {t}: cube moves {100 * move:.1f} cm (goal cube lifted {held_at_goal}) -> "
              f"{'success' if done else 'no'} after {steps} steps, final distance {100 * dist:.1f} cm", flush=True)
        env.close()
    n_ok = sum(r["success"] for r in results)
    lifted = [r for r in results if r["goal_cube_lifted"]]
    variant = ("box" if args.action_box else "nobox") + f"_seed{args.cem_seed}" + (
        "" if (args.samples, args.iterations, args.topk) == (300, 30, 30) else f"_s{args.samples}_i{args.iterations}_k{args.topk}")
    report = {"variant": variant, "cem": {"samples": args.samples, "iterations": args.iterations, "topk": args.topk}, "n": len(results), "successes": n_ok, "success_rate": n_ok / len(results), "min_move_m": args.min_move,
              "lifted_goals": len(lifted), "lifted_goal_successes": sum(r["success"] for r in lifted), "starts": results,
              "seconds": time.perf_counter() - t0}
    out_file = HERE / "results" / f"planner_hard_starts_{variant}.json"
    out_file.parent.mkdir(exist_ok=True)
    out_file.write_text(json.dumps(report, indent=1))
    print(f"{variant}: {n_ok}/{len(results)} successes ({100 * n_ok / len(results):.0f} %); goals with the cube lifted: "
          f"{report['lifted_goal_successes']}/{len(lifted)}; {report['seconds']:.0f} s; {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
