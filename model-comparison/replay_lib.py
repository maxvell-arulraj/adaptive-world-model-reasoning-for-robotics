"""Shared pieces of the short-task replay evaluation (``replay_tasks.py``, ``replay_eval.py``, ``replay_analyse.py``).

A replay task = one 25-step segment of a saved run of the adaptive reasoning system (router + confidence gate + LeWM / CEM
computed path, ``runs/adaptive``): the simulator state at the start of the segment, restored exactly, and the frame
rendered 25 executed steps later as a fixed goal image. Positions of the goal state (every cube, the gripper, the
gripper opening) are kept for the goal check.

* **Goal check** (``goal_check``), the same for every controller: every cube within ``TOL["cube_m"]`` (4 cm, the
  success radius of the OGBench cube tasks, ``CubeEnv._compute_successes``) of its goal position, the gripper within
  ``TOL["gripper_m"]`` (4 cm) of its goal position and the gripper opening within ``TOL["closure"]`` (0.2) of its goal
  value. The opening (``proprio/gripper_opening``) is about 0 open, about 0.6 closed on a cube and about 1 closed on
  nothing, so 0.2 separates open, holding and closed-empty. Positions are 3-D, in metres; yaw is not checked (the
  router ignores yaw by design, and the OGBench rule checks positions only). Two cubes: both cubes are checked, so a
  placed cube pushed away is a miss.
* **Restoring a start state** (``restore``): the light scene of ``light.py`` (dataset first state on the pixel-mode
  simulator), then the logged actions of the run up to the segment start, in order. MuJoCo is deterministic, so this
  gives the exact state of the original run; ``check_state`` compares the full physics state (``sim_state``) and the
  rendered frame with the copies stored by ``replay_tasks.py``.
* **Fixed goal** (``FixedGoal``): the goal source handed to the world-model controllers of ``actors.py`` in place of the
  changing expert goal of the full-task comparison (``light.RolloutGoals``).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

import light

# Folders: ``replay/`` built from ``runs/adaptive`` by default; the environment variables REPLAY_DIR and
# REPLAY_SOURCE_RUNS point the replay scripts elsewhere (``cem300_run_all.sh``: ``cem300/replay`` from ``cem300/runs/adaptive``).
REPLAY_DIR = Path(os.environ.get("REPLAY_DIR", light.HERE / "replay")).resolve()
TASKS_DIR = REPLAY_DIR / "tasks"
TASKS_INDEX = REPLAY_DIR / "tasks.json"
SOURCE_RUNS = Path(os.environ.get("REPLAY_SOURCE_RUNS", light.HERE / "runs" / "adaptive")).resolve()
INTEGRATED_SAMPLES = int(os.environ.get("REPLAY_INTEGRATED_SAMPLES", 900))   # CEM samples of the adaptive reasoning system's runs (labels only)
SEGMENT = 25          # goal offset in executed steps: goal_offset_steps of config/eval/cube.yaml (LeWM and fast LeWM)
BUDGET = 50           # step budget: eval_budget of the same configs
TOL = {"cube_m": 0.04, "gripper_m": 0.04, "closure": 0.2}
CUBE_MOVED_M = 0.01   # a cube "moves in the segment" when its start and goal positions differ by more than 1 cm

STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "time")


def md5(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def sim_state(env) -> dict:
    """Full physics state of the simulator (everything ``mj_step`` reads from the data, plus the clock)."""
    d = env._data
    return {k: np.array(getattr(d, k), copy=True) for k in STATE_FIELDS}


def positions(scene) -> dict:
    """Gripper position, gripper opening and cube positions of the current simulator state (metres)."""
    p = scene.cube_positions()
    return {"gripper": [float(v) for v in p["gripper"]], "closure": float(p["closure"]),
            "cubes": [[float(v) for v in p[f"cube_{k}"]] for k in range(1, scene.n_cubes + 1)]}


def logged_positions(entry: dict, kind: str) -> dict:
    """The same quantities from one state record of a saved run (``<scene>.json``, ``states[i]``)."""
    if kind == "two":
        cubes = [entry["cubes"][k]["cube"]["position_xyz"] for k in ("1", "2")]
    else:
        cubes = [entry["cube"]["position_xyz"]]
    return {"gripper": [float(v) for v in entry["gripper"]["position_xyz"]], "closure": float(entry["gripper"]["closure"]),
            "cubes": [[float(v) for v in c] for c in cubes]}


def position_error(a: dict, b: dict) -> float:
    """Largest absolute difference between two position records (any coordinate, the opening included)."""
    diffs = [np.max(np.abs(np.subtract(a["gripper"], b["gripper"]))), abs(a["closure"] - b["closure"])]
    diffs += [np.max(np.abs(np.subtract(x, y))) for x, y in zip(a["cubes"], b["cubes"])]
    return float(max(diffs))


def goal_check(pos: dict, goal: dict) -> dict:
    """Shared goal check (tolerances in ``TOL``): every cube position, the gripper position and the gripper opening."""
    cube_d = [float(np.linalg.norm(np.subtract(p, g))) for p, g in zip(pos["cubes"], goal["cubes"])]
    grip_d = float(np.linalg.norm(np.subtract(pos["gripper"], goal["gripper"])))
    open_d = abs(pos["closure"] - goal["closure"])
    cubes_ok = all(d <= TOL["cube_m"] for d in cube_d)
    return {"reached": bool(cubes_ok and grip_d <= TOL["gripper_m"] and open_d <= TOL["closure"]), "cubes_ok": bool(cubes_ok),
            "gripper_ok": bool(grip_d <= TOL["gripper_m"]), "closure_ok": bool(open_d <= TOL["closure"]),
            "cube_m": [round(d, 5) for d in cube_d], "gripper_m": round(grip_d, 5), "closure_diff": round(open_d, 4)}


def task_path(task_id: str) -> Path:
    return TASKS_DIR / f"{task_id.replace('@', '_')}.npz"


def load_index() -> dict:
    return json.loads(TASKS_INDEX.read_text())


def load_task(meta: dict) -> dict:
    z = np.load(task_path(meta["id"]))
    return {**meta, **{k: z[k] for k in z.files}}


def restore(task: dict):
    """Light scene of the run, then the logged actions up to the segment start (``prefix_actions``)."""
    scene = light.make_scene(task["kind"], task["episodes"])
    for a in task["prefix_actions"]:
        scene.step([float(v) for v in a])
    return scene


def frame_match(frame: np.ndarray, ref: np.ndarray) -> dict:
    """Compare two rendered frames. The renderer (MuJoCo on EGL) is not bit-exact: two renders of the same state in a
    row differ by 1 intensity level on a few dozen of the 50 176 pixels (seen: 7 to 62). Frames match when no value
    differs by more than ``FRAME_MAX_DIFF`` levels and at most ``FRAME_MAX_SHARE`` of the pixels differ at all."""
    d = np.abs(frame.astype(np.int16) - ref.astype(np.int16))
    px = int((d.max(axis=-1) > 0).sum())
    share = px / float(d.shape[0] * d.shape[1])
    return {"frame_equal": px == 0, "frame_pixels_differ": px, "frame_max_diff": int(d.max()), "frame_mean_abs_diff": round(float(d.mean()), 5),
            "frame_ok": bool(d.max() <= FRAME_MAX_DIFF and share <= FRAME_MAX_SHARE)}


FRAME_MAX_DIFF = 2
FRAME_MAX_SHARE = 0.005


def check_state(scene, task: dict, which: str = "start") -> dict:
    """Compare the simulator with the stored ``start`` (or ``goal``) state: physics arrays (must be identical) and the
    rendered frame (``frame_match``)."""
    now = sim_state(scene.env)
    worst = {k: float(np.max(np.abs(now[k] - task[f"{which}_{k}"]))) if np.size(now[k]) else 0.0 for k in STATE_FIELDS}
    frame = scene.env.render(camera="front_pixels")
    out = {"state_equal": all(v == 0.0 for v in worst.values()), "state_max_abs_diff": max(worst.values()), **frame_match(frame, task[f"{which}_frame"])}
    out["ok"] = out["state_equal"] and out["frame_ok"]
    return out


class FixedGoal:
    """Goal source for ``actors.LeWMActor`` / ``actors.FastLeWMActor``: the same goal frame at every plan."""

    description = (f"fixed replay goal: the frame rendered {SEGMENT} executed steps after the segment start in the adaptive reasoning "
                   "system's own run (not an expert frame)")

    def __init__(self, task: dict):
        self.frame = task["goal_frame"]
        self.md5 = md5(self.frame)
        g = task["goal"]
        self.info = {"goal_index": int(task["goal_step"]), "match_index": int(task["start_step"]), "stage": -1, "goal_stage": -1,
                     "how": "fixed replay goal", "episode": task["id"], "offset": SEGMENT,
                     "goal_gripper_xyz": [round(v, 4) for v in g["gripper"]], "goal_cube_xyz": [round(v, 4) for v in g["cubes"][0]]}
        self.n_steps = BUDGET

    def goal_for(self, entry) -> dict:
        return {"frame": self.frame, **self.info}
