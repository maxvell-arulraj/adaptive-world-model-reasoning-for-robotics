#!/usr/bin/env python3
"""Short-task replay evaluation, part 2: run LeWM + CEM or fast LeWM + CEM on the replay tasks (one model per process).

Tasks come from ``replay/tasks.json`` (``replay_tasks.py``); excluded tasks are skipped. For every task:

1. **Preparation (not timed)**: the start state is restored (``replay_lib.restore``: light scene + the logged actions
   of the adaptive reasoning system up to the segment start) and compared with the stored copy: the full physics state must be
   identical and the rendered frame must match within the renderer's own jitter (``replay_lib.frame_match``), otherwise
   the task is not run. The controller is reset with the fixed goal
   (``replay_lib.FixedGoal``: the frame rendered 25 executed steps later in the adaptive reasoning system's run) and its CEM
   random generator is reseeded (seed 42, the seed of both original ``config/eval/cube.yaml``).
2. **Control (timed)**: ``BUDGET`` = 50 steps, always played to the end. Both models follow their original protocol:
   one CEM plan of 25 simulator steps (LeWM: 5 blocks of 5 actions, receding horizon 5 blocks; fast LeWM: 1 step of
   5 blocks x 5 actions, receding horizon 1), executed in full, so plans at steps 0 and 25; CEM 300 samples,
   30 iterations, top 30; actions unclipped through the action scaler. Per step: controller time (``act`` minus the
   rendering of the frame the planner reads), simulator time, rendering time apart.
3. **Goal check after every step** (``replay_lib.goal_check``): first step at which it holds (``first_reach``);
   reached within 25 / within 50 steps.
4. **Checks**: the frame given to the first plan must be the stored start frame, the goal given to every plan the
   stored goal frame (md5; fast LeWM: also as received by its server), every plan 25 finite actions.

Lanes: ``lewm``, ``fast_lewm`` and ``check`` (no model: executes the adaptive reasoning system's own 25 actions from the
restored start and compares the reached state and frame with the stored goal; validation of the replay). Output:
``replay/runs/<lane>/<task>.json`` (+ ``frames/<task>.npz``: frames reached at steps 25 and 50). A task whose file
exists is skipped; a task that raises writes ``<task>.error.txt``, the lane goes on and exits with code 1.

    MUJOCO_GL=egl <test 9 venv>/bin/python replay_eval.py --model lewm --kind single
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

import light  # noqa: E402
import replay_lib as rp  # noqa: E402

LANES = ("lewm", "fast_lewm", "check")


def stamp() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def check_lane(meta: dict) -> dict:
    task = rp.load_task(meta)
    scene = rp.restore(task)
    start = rp.check_state(scene, task, "start")
    for a in task["segment_actions"]:
        scene.step([float(v) for v in a])
    goal = rp.check_state(scene, task, "goal")
    pos = rp.positions(scene)
    return {"task": meta["id"], "start": start, "goal": goal, "goal_position_error": rp.position_error(pos, task["goal"]),
            "goal_check": rp.goal_check(pos, task["goal"]), "ok": start["ok"] and goal["ok"]}


def run_task(meta: dict, actor, lane: str, latent=None) -> tuple[dict, dict]:
    task = rp.load_task(meta)
    scene = rp.restore(task)                                     # preparation, not timed
    start_check = rp.check_state(scene, task, "start")
    if not start_check["ok"]:
        raise RuntimeError(f"restored start differs from the stored one: {start_check}")
    goals = rp.FixedGoal(task)
    if goals.md5 != meta["goal_frame_md5"]:
        raise RuntimeError("stored goal frame does not match its md5 in tasks.json")
    actor.reset(goals=goals)
    lat = {"start": latent(task["start_frame"], task["goal_frame"])} if latent else None

    steps, plans, frames = [], [], {}
    first = None
    t_task = time.perf_counter()
    for k in range(rp.BUDGET):
        action, rec = actor.act(None, scene, None, k)
        a = np.array(action, dtype=float)
        t_s = time.perf_counter()
        scene.env.step(a)
        sim_s = time.perf_counter() - t_s
        pos = rp.positions(scene)
        chk = rp.goal_check(pos, task["goal"])
        render_s = rec.get("render_seconds", 0.0)
        row = {"k": k + 1, "planned": rec["planned"], "compute_s": round(rec["seconds"] - render_s, 6), "render_s": round(render_s, 6),
               "sim_s": round(sim_s, 6), "action": [round(float(v), 5) for v in a], "gripper": [round(v, 5) for v in pos["gripper"]],
               "closure": round(pos["closure"], 4), "cubes": [[round(v, 5) for v in c] for c in pos["cubes"]], "check": chk}
        steps.append(row)
        if rec["planned"]:
            p = {kk: v for kk, v in rec.items() if kk not in ("planned",)}
            p["k"] = k
            p["goal_ok"] = rec.get("goal_md5") == goals.md5 and rec.get("goal_md5_server", goals.md5) == goals.md5
            if k == 0:                                           # the frame the first plan read = the restored start (renderer tolerance)
                fm = rp.frame_match(actor._last_frame, task["start_frame"])
                p["start_frame_match"] = fm
                p["start_frame_ok"] = fm["frame_ok"] and rec.get("frame_md5") == rp.md5(actor._last_frame) and \
                    rec.get("frame_md5_server", rec.get("frame_md5")) == rec.get("frame_md5")
            p["actions_ok"] = rec.get("n_actions") == rp.SEGMENT and bool(rec.get("finite"))
            plans.append(p)
        if chk["reached"] and first is None:
            first = k + 1
        if k + 1 in (rp.SEGMENT, rp.BUDGET):                     # inspection frames and latent distance, not timed
            frames[f"frame_{k + 1}"] = scene.env.render(camera="front_pixels")
            if lat is not None:
                lat[str(k + 1)] = latent(frames[f"frame_{k + 1}"], task["goal_frame"])
    wall = time.perf_counter() - t_task

    comp = np.array([s["compute_s"] for s in steps])
    sim = np.array([s["sim_s"] for s in steps])
    d_grip = [s["check"]["gripper_m"] for s in steps]
    d_cube = [max(s["check"]["cube_m"]) for s in steps]
    out = {"task": meta["id"], "lane": lane, "kind": meta["kind"], "scene": meta["scene"], "start_step": meta["start_step"],
           "settings": actor.settings, "start_check": start_check, "seed": getattr(actor, "seed", None),
           "first_reach": first, "reached_25": first is not None and first <= rp.SEGMENT, "reached_50": first is not None,
           "check_at_25": steps[rp.SEGMENT - 1]["check"], "check_at_50": steps[-1]["check"],
           "min_gripper_m": round(min(d_grip), 5), "min_cube_m": round(min(d_cube), 5),
           "timing": {"plan_calls": len(plans), "plan_call_s": [round(float(p["seconds"] - p.get("render_seconds", 0.0)), 6) for p in plans],
                      "solver_s": [p.get("solve_seconds", p.get("plan_seconds")) for p in plans],
                      "compute_first25_s": round(float(comp[: rp.SEGMENT].sum()), 6), "compute_per_step_first25_s": round(float(comp[: rp.SEGMENT].mean()), 6),
                      "compute_all_s": round(float(comp.sum()), 6), "sim_first25_s": round(float(sim[: rp.SEGMENT].sum()), 6),
                      "reach_compute_s": round(float(comp[:first].sum()), 6) if first else None,
                      "reach_elapsed_s": round(float(comp[:first].sum() + sim[:first].sum()), 6) if first else None,
                      "render_s": round(float(sum(s["render_s"] for s in steps)), 6), "loop_wall_s": round(wall, 4)},
           "checks": {"goal_ok": all(p["goal_ok"] for p in plans), "start_frame_ok": bool(plans and plans[0].get("start_frame_ok")),
                      "actions_ok": all(p["actions_ok"] for p in plans)},
           "latent": lat, "plans": plans, "steps": steps,
           "written": datetime.datetime.now().isoformat(timespec="seconds")}
    return out, frames


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=LANES, required=True)
    p.add_argument("--kind", choices=["single", "two"], default=None)
    p.add_argument("--only", nargs="*", default=None, help="task ids")
    p.add_argument("--limit", type=int, default=None, help="first N tasks only (pilot)")
    p.add_argument("--out", default=str(rp.REPLAY_DIR / "runs"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    from pathlib import Path

    tasks = [t for t in rp.load_index()["tasks"] if not t["excluded"] and (a.kind is None or t["kind"] == a.kind)
             and (not a.only or t["id"] in a.only)]
    if a.limit:
        tasks = tasks[: a.limit]
    out_dir = Path(a.out) / a.model
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (out_dir / f"{rp.task_path(t['id']).stem}.json").exists()]
    print(f"[{stamp()}] lane {a.model}: {len(todo)} of {len(tasks)} tasks to do, output {out_dir}", flush=True)
    if not todo:
        return

    n_err = 0
    if a.model == "check":
        for meta in todo:
            try:
                r = check_lane(meta)
                (out_dir / f"{rp.task_path(meta['id']).stem}.json").write_text(json.dumps(r, indent=1))
                print(f"[{stamp()}] check {meta['id']:<18} start {r['start']['ok']} goal {r['goal']['ok']} (state diff {r['goal']['state_max_abs_diff']:.1e}, "
                      f"frame: {r['goal']['frame_pixels_differ']} px differ, max {r['goal']['frame_max_diff']}) goal check {r['goal_check']['reached']}", flush=True)
                n_err += 0 if r["ok"] else 1
            except Exception:  # noqa: BLE001
                n_err += 1
                (out_dir / f"{rp.task_path(meta['id']).stem}.error.txt").write_text(traceback.format_exc())
                print(f"[{stamp()}] check {meta['id']} ERROR\n{traceback.format_exc()}", flush=True)
        print(f"[{stamp()}] lane check done, {n_err} tasks failed", flush=True)
        sys.exit(1 if n_err else 0)

    import actors as ac

    t_load = time.perf_counter()
    latent = None
    if a.model == "lewm":
        actor = ac.LeWMActor(a.device, samples=300, iterations=30, topk=30, box=False, horizon=5, exec_steps=rp.SEGMENT, seed=a.seed, exec_clip=False)
        wm = actor.branch.wm

        def latent(frame, goal):                                 # diagnostic: squared latent distance (JEPA.get_cost criterion)
            import torch

            with torch.inference_mode():
                return round(float(((wm.embed(frame[None]) - wm.embed(goal[None])) ** 2).sum()), 3)
    else:
        actor = ac.FastLeWMActor(out_dir / "server.log", exec_steps=rp.SEGMENT, samples=300, iterations=30, topk=30, seed=a.seed,
                                 exec_clip=False, fast_buffered=True)
    actor.fingerprint = True
    first = rp.load_task(todo[0])
    warm = [round(actor.warm_up(first["start_frame"], first["goal_frame"]), 3) for _ in range(2)]
    print(f"[{stamp()}] {a.model} loaded in {time.perf_counter() - t_load:.0f} s (warm-up plans {warm} s, not timed)", flush=True)

    for meta in todo:
        stem = rp.task_path(meta["id"]).stem
        try:
            out, frames = run_task(meta, actor, a.model, latent)
            np.savez_compressed(out_dir / "frames" / f"{stem}.npz", **frames)
            (out_dir / f"{stem}.json").write_text(json.dumps(out))
            tm = out["timing"]
            ok = all(out["checks"].values())
            print(f"[{stamp()}] {a.model:<9} {meta['id']:<18} reach {str(out['first_reach']):>4} (25: {out['reached_25']!s:<5} 50: {out['reached_50']!s:<5}) "
                  f"min grip {100 * out['min_gripper_m']:5.1f} cm cube {100 * out['min_cube_m']:5.1f} cm | plans {tm['plan_call_s']} s, "
                  f"first 25 {tm['compute_first25_s']:.3f} s | checks {'ok' if ok else out['checks']}", flush=True)
            if not ok:
                n_err += 1
        except TimeoutError:
            if hasattr(actor, "proc"):
                actor.proc.kill()
            raise
        except Exception:  # noqa: BLE001
            n_err += 1
            (out_dir / f"{stem}.error.txt").write_text(traceback.format_exc())
            print(f"[{stamp()}] {a.model} {meta['id']} ERROR\n{traceback.format_exc()}", flush=True)
    if hasattr(actor, "close"):
        actor.close()
    print(f"[{stamp()}] lane {a.model} done, {n_err} tasks raised or failed a check", flush=True)
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
