#!/usr/bin/env python3
"""Short-task replay evaluation, part 1: build the tasks from the saved runs of the adaptive reasoning system.

Source: ``runs/adaptive/<scene>/`` of the full-task comparison (router + confidence gate + LeWM / CEM computed path,
design v3). Runs with an injected disturbance (scene ``plan`` not empty) are not used. Each remaining run is cut into
consecutive, non-overlapping segments of ``SEGMENT`` (25) executed steps: starts 0, 25, 50, ... as long as the goal
step (start + 25) is a state of the run's controller part (the settling steps after the stop are not used). Runs with
fewer than 25 executed steps give no task.

For every run the light scene is rebuilt (``light.make_scene``) and the logged actions are executed again in order.
At every step the replayed gripper position, gripper opening and cube positions are compared with the logged ones
(they must agree exactly: the same simulator, the same actions). At each segment start and goal the full physics
state (``replay_lib.sim_state``) and the ``front_pixels`` frame (224 x 224) are stored. A task whose goal check
(``replay_lib.goal_check``) already holds at the start is excluded.

Per task the adaptive reasoning system's own cost over its original 25-step segment is kept from the run log: per step the
computation time (``step_seconds - simulator_seconds``: router questions, gate network, CEM plan on a hand-over, action
mapping), the simulator time and the branch; and the first step of the segment at which its trajectory meets the goal
check (25 at the latest, the goal being its own state).

Output: ``replay/tasks/<task>.npz`` (frames, physics states, actions), ``replay/tasks.json`` (index: every task with its
positions, tags, adaptive reasoning system timings, exclusions), ``replay/validation/build_<kind>.json`` (replay errors per run,
rendered first frame against the dataset frame for one-cube runs).

    MUJOCO_GL=egl <test 9 venv>/bin/python replay_tasks.py --kind single
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

import light  # noqa: E402
import replay_lib as rp  # noqa: E402

rl = light.rl


def segment_timing(states: list, s: int, goal: dict, kind: str) -> dict:
    """Cost of the adaptive reasoning system over its original segment ``s .. s + 24`` (from the run log)."""
    steps = []
    for i in range(s, s + rp.SEGMENT):
        tm = states[i]["timing"]
        wm = states[i].get("world_model") or {}
        decided = tm["next_action_seconds"] > 0 or tm["plan_seconds"] > 0
        steps.append({"compute_s": tm["step_seconds"] - tm["simulator_seconds"], "sim_s": tm["simulator_seconds"], "step_s": tm["step_seconds"],
                      "branch": states[i].get("branch"), "decision": decided, "wm_plan": tm["plan_seconds"] > 0,
                      "router_s": tm["next_action_seconds"] + tm["movement_seconds"], "gate_s": tm["network_seconds"], "cem_s": tm["plan_seconds"],
                      "committed_plan_step": bool(wm.get("committed"))})
    reach = None
    for j in range(1, rp.SEGMENT + 1):
        if rp.goal_check(rp.logged_positions(states[s + j], kind), goal)["reached"]:
            reach = j
            break
    comp = [x["compute_s"] for x in steps]
    calls = [x["compute_s"] for x in steps if x["decision"]]
    return {"steps": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()} for x in steps],
            "compute_total_s": round(float(np.sum(comp)), 6), "compute_per_step_s": round(float(np.mean(comp)), 6),
            "decision_calls": len(calls), "decision_call_mean_s": round(float(np.mean(calls)), 6) if calls else None,
            "router_calls": sum(1 for x in steps if x["router_s"] > 0), "wm_plans": sum(1 for x in steps if x["wm_plan"]),
            "wm_steps": sum(1 for x in steps if x["branch"] == "world_model"),
            "reach_step": reach, "reach_compute_s": round(float(np.sum(comp[:reach])), 6) if reach else None,
            "reach_elapsed_s": round(float(sum(x["step_s"] for x in steps[:reach])), 6) if reach else None}


def build_run(sid: str, spec: dict, log) -> tuple[list[dict], dict]:
    run_dir = rp.SOURCE_RUNS / sid
    summary = json.loads((run_dir / "summary.json").read_text())
    full = json.loads((run_dir / f"{sid}.json").read_text())
    states, kind = full["states"], spec["kind"]
    n = int(summary["steps"])                                   # executed controller steps; states[n] = the stop state
    run_info = {"scene": sid, "kind": kind, "steps": n, "stop_reason": summary["stop_reason"], "stable_success": summary["stable_success"]}
    for i in range(n + 1):
        assert states[i]["step"] == i, (sid, i, states[i]["step"])
    for i in range(n):
        assert "action" in states[i] and not str(states[i]["action"]["source"]).startswith(("settle", "injection")), (sid, i)
    if n < rp.SEGMENT:
        return [], {**run_info, "excluded": f"shorter than {rp.SEGMENT} executed steps"}
    starts = list(range(0, n - rp.SEGMENT + 1, rp.SEGMENT))
    need = sorted(set(starts) | {s + rp.SEGMENT for s in starts})
    actions = np.asarray([states[i]["action"]["values"] for i in range(n)], np.float64)

    t0 = time.perf_counter()
    scene = light.make_scene(kind, spec["episodes"])
    snaps, worst = {}, 0.0
    for t in range(need[-1] + 1):
        pos = rp.positions(scene)
        worst = max(worst, rp.position_error(pos, rp.logged_positions(states[t], kind)))
        if t in need:
            snaps[t] = {"state": rp.sim_state(scene.env), "frame": scene.env.render(camera="front_pixels"), "pos": pos}
        if t < need[-1]:
            scene.step([float(v) for v in actions[t]])
    run_info.update({"replayed_steps": need[-1], "max_position_error": worst, "replay_seconds": round(time.perf_counter() - t0, 2)})
    if kind == "single":                                        # renderer against the dataset frames LeWM was trained on
        ref = rl.load_episode(rl.DATASET, spec["episodes"][0], 0, 0, with_pixels=True)["pixels"][0]
        run_info["first_frame_vs_dataset_mean_abs"] = round(float(np.mean(np.abs(snaps[0]["frame"].astype(np.int16) - np.asarray(ref).astype(np.int16)))), 4)

    tasks = []
    for s in starts:
        g = s + rp.SEGMENT
        start, goal = snaps[s], snaps[g]
        at_start = rp.goal_check(start["pos"], goal["pos"])
        handled = [int(states[i].get("handled_cube") or 1) for i in range(s, g + 1)]
        moved = [k + 1 for k, (a, b) in enumerate(zip(start["pos"]["cubes"], goal["pos"]["cubes"])) if np.linalg.norm(np.subtract(a, b)) > rp.CUBE_MOVED_M]
        meta = {"id": f"{sid}@{s:03d}", "scene": sid, "kind": kind, "episodes": spec["episodes"], "start_step": s, "goal_step": g,
                "run_steps": n, "run_stop": summary["stop_reason"], "run_stable_success": summary["stable_success"],
                "start": start["pos"], "goal": goal["pos"], "check_at_start": at_start,
                "excluded": "goal already satisfied at the start" if at_start["reached"] else None,
                "phase_start": states[s]["router"]["phase"], "phase_goal": states[g]["router"]["phase"],
                "handled_cube_start": handled[0], "handled_cube_goal": handled[-1],
                "handled_cube_major": int(np.bincount(handled).argmax()), "cubes_moved": moved,
                "gripper_move_m": round(float(np.linalg.norm(np.subtract(goal["pos"]["gripper"], start["pos"]["gripper"]))), 4),
                "start_frame_md5": rp.md5(start["frame"]), "goal_frame_md5": rp.md5(goal["frame"]),
                "integrated": segment_timing(states, s, goal["pos"], kind)}
        arrays = {"start_frame": start["frame"], "goal_frame": goal["frame"], "prefix_actions": actions[:s], "segment_actions": actions[s:g]}
        for which, snap in (("start", start), ("goal", goal)):
            arrays.update({f"{which}_{k}": v for k, v in snap["state"].items()})
        rp.TASKS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rp.task_path(meta["id"]), **arrays)
        tasks.append(meta)
    log(f"{sid:<14} {n:>3} steps, {len(tasks)} segments ({sum(1 for t in tasks if t['excluded'])} excluded), max replay error "
        f"{worst:.2e}" + (f", first frame vs dataset {run_info['first_frame_vs_dataset_mean_abs']:.3f}/255" if kind == "single" else ""))
    return tasks, run_info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=["single", "two"], required=True)
    p.add_argument("--only", nargs="*", default=None, help="scene ids (default: every run of the kind)")
    a = p.parse_args()

    scenes = json.loads((light.HERE / "scenes_v1.json").read_text())["scenes"]
    chosen = [s for s in scenes if s["kind"] == a.kind and not (a.only and s["id"] not in a.only)]
    skipped = [{"scene": s["id"], "kind": s["kind"], "excluded": f"injected disturbance {'+'.join(s['plan'])}"} for s in chosen if s["plan"]]
    chosen = [s for s in chosen if not s["plan"]]
    rp.REPLAY_DIR.mkdir(exist_ok=True)
    (rp.REPLAY_DIR / "validation").mkdir(exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    tasks, runs = [], []
    for spec in chosen:
        t, info = build_run(spec["id"], spec, log)
        tasks += t
        runs.append(info)
    index = rp.load_index() if rp.TASKS_INDEX.exists() else {"tasks": [], "runs": []}
    index["tasks"] = [t for t in index["tasks"] if t["kind"] != a.kind] + tasks
    index["runs"] = [r for r in index["runs"] if r["kind"] != a.kind] + runs + skipped
    index.update({"segment": rp.SEGMENT, "budget": rp.BUDGET, "tolerances": rp.TOL, "cube_moved_m": rp.CUBE_MOVED_M,
                  "source": str(rp.SOURCE_RUNS.relative_to(light.HERE)), "written": datetime.datetime.now().isoformat(timespec="seconds"),
                  "note": "goals were generated by the adaptive reasoning system (its own state 25 executed steps after the start)"})
    rp.TASKS_INDEX.write_text(json.dumps(index, indent=1))
    used = [t for t in tasks if not t["excluded"]]
    errs = [r["max_position_error"] for r in runs if "max_position_error" in r]
    report = {"kind": a.kind, "runs": len(runs), "runs_excluded": [r for r in runs + skipped if r.get("excluded")],
              "tasks": len(tasks), "tasks_used": len(used), "tasks_excluded": [t["id"] for t in tasks if t["excluded"]],
              "max_position_error_all_runs": max(errs) if errs else None, "runs_detail": runs}
    (rp.REPLAY_DIR / "validation" / f"build_{a.kind}.json").write_text(json.dumps(report, indent=1))
    log(f"{a.kind}: {len(runs)} runs ({sum(1 for r in runs if r.get('excluded'))} too short, {len(skipped)} disturbed runs not used), "
        f"{len(tasks)} segments, {len(used)} tasks used, {len(tasks) - len(used)} excluded (goal satisfied at start); "
        f"largest replay error {max(errs) if errs else float('nan'):.2e}")


if __name__ == "__main__":
    main()
