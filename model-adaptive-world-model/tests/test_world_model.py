#!/usr/bin/env python3
"""Focused test of the world-model branch: the LeWM port loads, predicts and plans like the original.

1. **Load**: the checkpoint loads strictly into the blocks of ``original-lewm`` (no missing or unexpected tensor) after the
   renaming of the encoder tensors (``transformers`` 4.57 -> 5.12 names).
2. **Embeddings**: LeWM is trained with SIGReg, which pushes the embeddings of the data toward an isotropic standard
   Gaussian; on ``--n-frames`` random dataset frames the per-dimension mean must stay near 0 and the standard deviation
   near 1 (a wrong renaming of the encoder destroys this).
3. **Prediction**: on ``--n-clips`` random clips (frames t, t+5, t+10, t+15 and the 15 actions in between) the predictor,
   given three frames and three action blocks, predicts the embedding of t+15. Its error is compared with the copy
   baseline (embedding of t+10) and with the same prediction from the action blocks of another clip; the predictor must
   beat both clearly.
4. **Planning in the simulator** (``--n-eval`` starts, default the 10 of the upstream evaluation): the upstream protocol
   of ``original-lewm/eval.py`` with ``config/eval/cube.yaml`` (start rows drawn with ``numpy.random.default_rng(42)``
   among the rows at least 26 steps before the end of their episode, goal = the dataset frame 25 steps later, target =
   the goal cube position, success = cube within 4 cm of it, budget 50 steps, plans of 5 blocks of 5 steps executed in
   full, stop at success), through ``adaptive_wm.cem.CEMSolver`` and the test 9 simulator (pixel mode, the frames of the
   dataset). Reference: ``datasets/stablewm-data/cube/ogb_cube_results.txt`` (9 of 10 with the original packages). The
   zero-action baseline (the arm holds still for 50 steps) is reported next to it, because some starts are already
   within the success ball.

Runs in the test 9 venv on the GPU (about 1 GB of GPU memory, about 1.5 GB of RAM):

    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python tests/test_world_model.py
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

UPSTREAM = {"successes": [True, True, True, False, True, True, True, True, True, True], "rate": 90.0}


def upstream_starts(f, n: int, seed: int = 42, goal_offset: int = 25) -> list[tuple[int, int]]:
    """The start rows of ``original-lewm/eval.py`` (same arithmetic on the same columns)."""
    ep_idx, step_idx = f["ep_idx"][:], f["step_idx"][:]
    ep_len = f["ep_len"][:]
    max_start = ep_len - goal_offset - 1
    valid = np.nonzero(step_idx <= max_start[ep_idx])[0]
    g = np.random.default_rng(seed)
    pick = g.choice(len(valid) - 1, size=n, replace=False)
    rows = np.sort(valid[pick])
    return [(int(ep_idx[r]), int(step_idx[r])) for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--n-clips", type=int, default=128)
    parser.add_argument("--n-eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--action-box", action="store_true", help="box-constrained CEM (the default of the adaptive reasoning system's loop)")
    parser.add_argument("--no-exec-clip", action="store_true", help="execute the plan unclipped, as upstream does")
    parser.add_argument("--cem-seed", type=int, default=42)
    parser.add_argument("--skip-checks", action="store_true", help="only part 4 (planning)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    t_all = time.perf_counter()
    variant = ("box" if args.action_box else "nobox") + ("_noclip" if args.no_exec_clip else "_clip") + f"_seed{args.cem_seed}"
    args.out = args.out or HERE / "results" / f"test_world_model_{variant}.json"
    report: dict = {}
    ok = True

    # 1. load
    wm = LeWorldModel(device="cuda")
    report["load"] = {**wm.load_report, "parameters": wm.n_params}
    ok &= not wm.load_report["missing"] and not wm.load_report["unexpected"]
    print(f"1. load: {wm.load_report['tensors']} tensors, {wm.load_report['encoder_renamed']} of {wm.load_report['encoder_tensors']} encoder "
          f"tensors renamed, missing {len(wm.load_report['missing'])}, unexpected {len(wm.load_report['unexpected'])}; {wm.n_params} parameters")

    rng = np.random.default_rng(args.seed)
    f = h5py.File(paths.DATASET, "r")
    ep_off, ep_len = f["ep_offset"][:], f["ep_len"][:]
    n_ep = len(ep_len)

    if args.skip_checks:
        args.n_frames, args.n_clips = 8, 4
    # 2. embedding statistics
    rows = np.sort(rng.choice(len(f["action"]), size=args.n_frames, replace=False))
    frames = np.stack([f["pixels"][int(r)] for r in rows])
    e = wm.embed(frames).float().cpu().numpy()
    mean_abs, std_mean = float(np.abs(e.mean(0)).mean()), float(e.std(0).mean())
    report["embeddings"] = {"frames": int(len(rows)), "mean_abs_of_dim_means": mean_abs, "mean_of_dim_stds": std_mean, "dim": int(e.shape[1])}
    good = mean_abs < 0.3 and 0.6 < std_mean < 1.4
    ok &= good or args.skip_checks
    print(f"2. embeddings of {len(rows)} frames: |mean| per dim {mean_abs:.3f}, std per dim {std_mean:.3f} (SIGReg target 0 and 1) -> {'ok' if good else 'BAD'}")

    # 3. prediction against baselines
    clips = []
    for _ in range(args.n_clips):
        ep = int(rng.integers(n_ep))
        t = int(rng.integers(0, ep_len[ep] - 16))
        base = int(ep_off[ep]) + t
        fr = np.stack([f["pixels"][base + k] for k in (0, 5, 10, 15)])
        act = f["action"][base: base + 15]
        clips.append((fr, act))
    fr_all = np.concatenate([c[0] for c in clips])
    emb = wm.embed(fr_all).view(len(clips), 4, -1)
    blocks = torch.from_numpy(np.stack([wm.normalizer.to_blocks(np.nan_to_num(c[1])) for c in clips])).to(wm.device)   # (N, 3, 25)
    with torch.inference_mode():
        pred = wm.predict_next(emb[:, :3], blocks)
        shuffled = wm.predict_next(emb[:, :3], blocks[torch.roll(torch.arange(len(clips)), 1)])
    target = emb[:, 3]
    err = lambda a: float(((a - target) ** 2).sum(-1).mean())   # noqa: E731
    p_err, c_err, s_err = err(pred), err(emb[:, 2]), err(shuffled)
    report["prediction"] = {"clips": len(clips), "predictor": p_err, "copy_baseline": c_err, "shuffled_actions": s_err}
    good = p_err < 0.5 * c_err and p_err < 0.5 * s_err
    ok &= good or args.skip_checks
    print(f"3. prediction of t+15 from t, t+5, t+10 on {len(clips)} clips (squared latent error): predictor {p_err:.2f}, copy {c_err:.2f}, "
          f"actions of another clip {s_err:.2f} -> {'ok' if good else 'BAD'}")

    # 4. planning in the simulator: the upstream evaluation protocol
    paths.add_paths(router=True)
    import check_simulator as cs

    starts = upstream_starts(f, args.n_eval)
    from adaptive_wm.world_model import FRAMESKIP as FS
    low = np.tile((-1.0 - wm.normalizer.mean) / wm.normalizer.std, FS) if args.action_box else None
    high = np.tile((1.0 - wm.normalizer.mean) / wm.normalizer.std, FS) if args.action_box else None
    solver = CEMSolver(wm, horizon=5, action_dim=wm.action_block_dim, device=wm.device, seed=args.cem_seed, action_low=low, action_high=high)
    envs, goals, state = [], [], []
    for ep, t in starts:
        data = cs.load_episode(paths.DATASET, ep, t, t + 25, with_pixels=True)
        env = cs.make_env()
        cs.set_state(env, data, 0)
        goal_cube = np.asarray(data["privileged_block_0_pos"][25], float)
        env._data.mocap_pos[env._cube_target_mocap_ids[0]] = goal_cube
        import mujoco
        mujoco.mj_forward(env._model, env._data)
        envs.append(env)
        goals.append({"frame": data["pixels"][25], "cube": goal_cube})
        cube0 = np.asarray(env._data.joint("object_joint_0").qpos[:3])
        state.append({"done": bool(np.linalg.norm(cube0 - goal_cube) <= 0.04), "steps": 0, "plans": 0, "clipped": 0, "plan_seconds": []})

    def cube_dist(i: int) -> float:
        return float(np.linalg.norm(np.asarray(envs[i]._data.joint("object_joint_0").qpos[:3]) - goals[i]["cube"]))

    # zero-action baseline on separate copies of the starts
    zero_success = []
    for ep, t in starts:
        data = cs.load_episode(paths.DATASET, ep, t, t + 25, with_pixels=False)
        env = cs.make_env()
        cs.set_state(env, data, 0)
        goal_cube = np.asarray(data["privileged_block_0_pos"][25], float)
        hit = False
        for _ in range(51):
            hit |= bool(np.linalg.norm(np.asarray(env._data.joint("object_joint_0").qpos[:3]) - goal_cube) <= 0.04)
            env.step(np.zeros(5))
        zero_success.append(hit)
        env.close()
    initial_success = [s["done"] for s in state]
    for _round in range(2):                                   # budget 50 = two plans of 25 executed steps
        planned = {}
        for i in range(len(envs)):                            # all envs plan first, in order (the upstream batch loop)
            if state[i]["done"]:
                continue
            frame = envs[i].render(camera="front_pixels")
            px, gx = wm.preprocess(frame[None]), wm.preprocess(goals[i]["frame"][None])
            info = {"pixels": px.view(1, 1, *px.shape[1:]), "goal": gx.view(1, 1, *gx.shape[1:]), "action": torch.zeros(1, 1, wm.action_block_dim, device=wm.device)}
            out = solver.solve(info)
            raw = wm.normalizer.from_blocks(out["actions"][0].numpy())
            state[i]["clipped"] += int((np.abs(raw) > 1).sum())
            state[i]["plan_seconds"].append(out["seconds"])
            state[i]["plans"] += 1
            planned[i] = raw if args.no_exec_clip else np.clip(raw, -1, 1)
        for i, acts in planned.items():
            for a in acts:
                envs[i].step(a)
                state[i]["steps"] += 1
                if cube_dist(i) <= 0.04:
                    state[i]["done"] = True
                    break
    succ = [s["done"] for s in state]
    rate = 100.0 * np.mean(succ)
    plan_s = [x for s in state for x in s["plan_seconds"]]
    report["planning"] = {"starts": starts, "successes": succ, "success_rate": rate, "zero_action_successes": zero_success,
                          "zero_action_rate": 100.0 * float(np.mean(zero_success)), "successful_at_start": initial_success,
                          "final_cube_distance_m": [round(cube_dist(i), 4) for i in range(len(envs))],
                          "plans": sum(s["plans"] for s in state), "plan_seconds_mean": float(np.mean(plan_s)) if plan_s else None,
                          "clipped_values": sum(s["clipped"] for s in state), "upstream": UPSTREAM if args.n_eval == 10 else None,
                          "variant": {"action_box": args.action_box, "exec_clip": not args.no_exec_clip, "cem_seed": args.cem_seed}}
    print(f"4. planning ({variant}), upstream protocol on {len(starts)} starts {starts}:")
    print(f"   success {sum(succ)}/{len(succ)} ({rate:.0f} %) {succ}; upstream {UPSTREAM['successes'] if args.n_eval == 10 else '-'}")
    print(f"   zero-action baseline {sum(zero_success)}/{len(zero_success)} {zero_success}; already within 4 cm at the start {sum(initial_success)}")
    print(f"   {report['planning']['plans']} plans, {np.mean(plan_s):.2f} s per plan; {report['planning']['clipped_values']} action values clipped to [-1, 1]")
    good = rate >= 70.0 and sum(succ) > sum(zero_success)
    ok &= good
    report["seconds"] = time.perf_counter() - t_all
    report["result"] = "PASS" if ok else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"RESULT {report['result']} ({report['seconds']:.0f} s); report {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
