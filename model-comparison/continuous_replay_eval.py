"""Evaluate the unchanged continuous policy on existing replay starts and goal checks.

The shared scene rules select the active cube and its placement target. The policy
does not consume the replay goal image or goal state. Replay attainment therefore
measures whether a normal placement trajectory passes through the stored goal.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import json
from pathlib import Path
import time

import numpy as np

import actors
import replay_lib as rp


@contextmanager
def omit_unused_pixels(scene):
    """Skip unused step-observation images while retaining explicit render calls."""
    original = scene.env.get_pixel_observation
    scene.env.get_pixel_observation = lambda: np.empty((0,), dtype=np.uint8)
    try:
        yield
    finally:
        scene.env.get_pixel_observation = original


def restore_state(task):
    """Restore identical physics without rendering discarded prefix observations."""
    scene = rp.light.make_scene(task["kind"], task["episodes"])
    with omit_unused_pixels(scene):
        for action in task["prefix_actions"]:
            scene.step([float(value) for value in action])
    return scene


def state_step(scene, action):
    with omit_unused_pixels(scene):
        return scene.step(action)


def evaluate(meta, actor):
    task = rp.load_task(meta)
    scene = restore_state(task)
    start_check = rp.check_state(scene, task, "start")
    if not start_check["state_equal"]:
        raise ValueError(f"Restored start mismatch: {meta['id']}")
    for action in task["segment_actions"]:
        state_step(scene, [float(value) for value in action])
    reference_goal_check = rp.check_state(scene, task, "goal")
    if not reference_goal_check["state_equal"]:
        raise ValueError(f"Reference replay goal mismatch: {meta['id']}")
    scene = restore_state(task)
    restored_again = rp.check_state(scene, task, "start")
    if not restored_again["state_equal"]:
        raise ValueError(f"Evaluation start mismatch: {meta['id']}")
    actor.reset()
    steps, frames = [], {}
    first_reach = None
    for step in range(1, rp.BUDGET + 1):
        observation = scene.observe()
        actor.observe(observation, None)
        action, timing = actor.act(observation, scene, None, step - 1)
        action = np.asarray(action, dtype=float)
        if action.shape != (5,) or not np.isfinite(action).all():
            raise ValueError("Policy action must contain five finite values")
        sim_start = time.perf_counter()
        state_step(scene, action.tolist())
        sim_seconds = time.perf_counter() - sim_start
        position = rp.positions(scene)
        goal_check = rp.goal_check(position, task["goal"])
        if goal_check["reached"] and first_reach is None:
            first_reach = step
        steps.append({"step": step, "active_cube": int(observation.k or 1),
                      "compute_s": timing["seconds"], "sim_s": sim_seconds,
                      "action": action.tolist(), "positions": position, "goal_check": goal_check})
        if step in (rp.SEGMENT, rp.BUDGET):
            frames[f"frame_{step}"] = scene.env.render(camera="front_pixels")
    compute = np.asarray([row["compute_s"] for row in steps])
    simulation = np.asarray([row["sim_s"] for row in steps])
    return {
        "task": meta["id"], "scene": meta["scene"], "kind": meta["kind"],
        "start_step": meta["start_step"], "model": actor.settings,
        "protocol": {"cube_selection": "Shared scene rules, unchanged",
                     "policy_goal": "Active cube's normal placement target",
                     "replay_goal_supplied_to_policy": False,
                     "step_pixel_observations": "Skipped because the controller uses state values; explicit inspection frames retained",
                     "interpretation": "Replay goal attainment is a diagnostic, not goal-conditioned task success",
                     "budget": rp.BUDGET, "tolerances": rp.TOL},
        "start_check": restored_again, "reference_goal_check": reference_goal_check,
        "first_reach": first_reach,
        "reached_25": first_reach is not None and first_reach <= rp.SEGMENT,
        "reached_50": first_reach is not None,
        "check_at_25": steps[rp.SEGMENT - 1]["goal_check"],
        "check_at_50": steps[-1]["goal_check"],
        "timing": {"calls_first25": rp.SEGMENT,
                   "compute_first25_s": float(compute[:rp.SEGMENT].sum()),
                   "compute_per_step_first25_s": float(compute[:rp.SEGMENT].mean()),
                   "reach_compute_s": float(compute[:first_reach].sum()) if first_reach else None,
                   "reach_elapsed_s": float((compute + simulation)[:first_reach].sum()) if first_reach else None},
        "checks": {"restored_start_physics": restored_again["state_equal"],
                   "reference_goal_physics": reference_goal_check["state_equal"], "finite_actions": True,
                   "goal_check_recomputed": all(row["goal_check"] == rp.goal_check(row["positions"], task["goal"]) for row in steps)},
        "steps": steps, "written": datetime.datetime.now().isoformat(timespec="seconds"),
    }, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("single", "two"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=rp.REPLAY_DIR / "runs" / "continuous")
    args = parser.parse_args()
    tasks = [task for task in rp.load_index()["tasks"] if not task["excluded"] and task["kind"] == args.kind]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    todo = [task for task in tasks if not (args.out / f"{rp.task_path(task['id']).stem}.json").exists()]
    if not todo:
        print("All selected replay results already exist.")
        return
    actor = actors.ContinuousActor()
    scene = restore_state(rp.load_task(todo[0]))
    observation = scene.observe()
    for _ in range(10):
        actor.observe(observation, None)
        actor.act(observation, scene, None, 0)
    print(f"Unmeasured warm-up complete; {len(todo)} replay tasks pending.", flush=True)
    for task in todo:
        result, frames = evaluate(task, actor)
        if not all(result["checks"].values()):
            raise ValueError(f"Replay checks failed: {task['id']}")
        stem = rp.task_path(task["id"]).stem
        np.savez_compressed(args.out / "frames" / f"{stem}.npz", **frames)
        (args.out / f"{stem}.json").write_text(json.dumps(result) + "\n")
        print(f"{task['id']}: first reach {result['first_reach']}, "
              f"25-step compute {result['timing']['compute_first25_s']:.5f} s; checks passed", flush=True)


if __name__ == "__main__":
    main()
