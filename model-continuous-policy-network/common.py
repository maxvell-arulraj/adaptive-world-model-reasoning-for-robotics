"""Shared pieces of the continuous policy data: scenes, raw observation, expert, noise and the staged loop.

Everything below the policy is the simulator code of the router experiments, imported and not edited: the scenes and
the stable-completion check of ``4.training-round-3/rollout_loop.py``, the setup scripts (triggers and primitives) of
``6.training-round-5/variant_loop.py`` and the two-cube perception of test 9 setup 2. What is new here:

* **light scenes**: a scene is built from the stored first state of a dataset episode only (no stage 8 records), so any
  of the 10 000 episodes of ``cube_single_expert.h5`` can be a scene; one simulator per process is reused;
* **raw observation**: 15 numbers read from the perception dict of the cube to handle (``RAW_FIELDS``), the same dict
  the router's situation text is written from, and the same dict the round 9 runs store per step;
* **expert**: the closed-loop cube oracle of OGBench (``CubeMarkovOracle``), called as a pure function of the raw
  observation, so it labels any state: a state of a new rollout, a state reached after noise, a stored round 9 state;
* **staged loop**: the round 5 variant loop with an ``actor`` (the expert now, a trained policy later) in the seat of
  the router: the setup stages drive the scene with the rule policy and the scripts, then the actor drives.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NET = ROOT / "experiments" / "5.router-confidence-network"
ROUND9 = NET / "10.training-round-9"   # round 9 runs (regenerated, git-ignored) and split_v9.json, read only
sys.path.insert(0, str(NET / "6.training-round-5"))
import variant_loop as vl  # noqa: E402  (installs the paths of the router tests and of the shared modules)

rl = vl.rl
st, ee, cl, cn = rl.st, rl.ee, rl.cl, rl.cn
DATASET = rl.DATASET
FINISHED = rl.FINISHED

RAW_FIELDS = ["gripper_x", "gripper_y", "gripper_z", "gripper_yaw", "gripper_opening", "gripper_opening_velocity", "gripper_contact",
              "cube_x", "cube_y", "cube_z", "cube_yaw", "target_x", "target_y", "target_z", "target_yaw"]
ACTION_FIELDS = ["dx", "dy", "dz", "dyaw", "gripper"]
SOURCES = {"actor": 0, "setup_rules": 1, "setup_script": 2, "injection_script": 3, "rules_after_handover": 4,
           "r9_router": 10, "r9_setup": 11, "r9_injection": 12, "r9_settle": 13, "r9_rules": 14}
FINAL_HEIGHT_M = 0.25           # the expert ends above the target at this height (the OGBench oracle draws a random end pose)
STEP_CAP = {"single": 250, "two": 500}       # actor steps after the hand-over
SETUP_CAP = vl.SETUP_CAP


# ---------------------------------------------------------------------------------------------
# Raw observation and expert
# ---------------------------------------------------------------------------------------------
def raw_from_record(rec: dict) -> np.ndarray:
    """The 15 raw numbers of one perception dict (metres, radians): gripper, cube to handle, its target."""
    g, c, t = rec["gripper"], rec["cube"], rec["target"]
    return np.array([*g["position_xyz"], g["yaw"], g["closure"], g["closure_velocity"], g["contact_raw"],
                     *c["position_xyz"], c["yaw"], *t["position_xyz"], t["yaw"] if t.get("yaw") is not None else 0.0], dtype=np.float64)


_ORACLE: list = [None]


def _oracle():
    if _ORACLE[0] is None:
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

        _ORACLE[0] = CubeMarkovOracle(env=None, min_norm=0.4)     # OGBench defaults (min_norm 0.4 as in its data collection)
    return _ORACLE[0]


def expert_action(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    """(action, done) of the OGBench closed-loop cube oracle for one raw observation.

    The oracle keeps no memory between calls: its only state, the end pose, is fixed here to a point above the target
    (``FINAL_HEIGHT_M``) with the current gripper yaw, so the same state always gets the same action. ``done`` is the
    oracle's own flag: the cube is on the target, the fingers are open and the gripper has reached the end pose.
    """
    o = _oracle()
    o._done, o._step, o._max_step = False, 0, 10**9
    o._final_pos = np.array([raw[11], raw[12], FINAL_HEIGHT_M])
    o._final_yaw = float(raw[3])
    info = {"proprio/effector_pos": raw[0:3], "proprio/effector_yaw": raw[3:4], "proprio/gripper_opening": float(raw[4]),
            "proprio/gripper_contact": float(raw[6]), "privileged/target_block": 0, "privileged/block_0_pos": raw[7:10],
            "privileged/block_0_yaw": raw[10:11], "privileged/target_block_pos": raw[11:14], "privileged/target_block_yaw": raw[14:15]}
    action = np.asarray(o.select_action(None, info), dtype=np.float64)
    return action, bool(o._done)


class Noise:
    """Executed-action noise of a noisy rollout; the stored label stays the clean expert action.

    Every step: Gaussian noise on dx, dy, dz and dyaw. Now and then a burst: a random move held for a few steps, in a
    fifth of the bursts with the gripper command flipped (an early close, or a drop of the carried cube).
    """

    def __init__(self, rng: np.random.Generator, sigma: float = 0.2, burst_p: float = 0.03, burst_steps: tuple = (2, 6), flip_p: float = 0.2):
        self.rng, self.sigma, self.burst_p, self.burst_steps, self.flip_p = rng, sigma, burst_p, burst_steps, flip_p
        self.left, self.move, self.flip = 0, None, False

    def apply(self, action: np.ndarray) -> np.ndarray:
        a = np.array(action, dtype=np.float64)
        if self.left == 0 and self.rng.random() < self.burst_p:
            self.left = int(self.rng.integers(self.burst_steps[0], self.burst_steps[1] + 1))
            self.move = self.rng.uniform(-1, 1, size=3)
            self.flip = bool(self.rng.random() < self.flip_p)
        if self.left > 0:
            self.left -= 1
            a[:3] = self.move
            if self.flip:
                a[4] = -a[4]
        else:
            a[:4] += self.rng.normal(0.0, self.sigma, size=4)
        return np.clip(a, -1.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Light scenes: any dataset episode, one simulator per process
# ---------------------------------------------------------------------------------------------
_ENVS: dict = {}


def _env(kind: str):
    """The simulator of this process for a scene kind, reset as a new one (state observations: nothing is rendered)."""
    if kind not in _ENVS:
        from ogbench.manipspace.envs.cube_env import CubeEnv

        _ENVS[kind] = CubeEnv(env_type="single" if kind == "single" else "double", mode="data_collection", ob_type="states",
                              terminate_at_goal=False, visualize_info=False, pixel_transparent_arm=False, width=224, height=224)
    env = _ENVS[kind]
    env.reset(seed=0)
    return env


def first_state(episode: int, dataset: Path = DATASET) -> dict:
    return rl.load_episode(dataset, episode, 0, 0, with_pixels=False)


class LightSingle(rl.SingleCubeScene):
    def __init__(self, episodes: list[int], dataset: Path = DATASET):
        rl.Scene.__init__(self, episodes, dataset)
        self.data = first_state(episodes[0], dataset)
        self.expert_steps = 0
        self.env = _env("single")
        rl.set_state(self.env, self.data, 0)
        self.target_xyz = [float(v) for v in np.asarray(self.data["privileged_target_block_pos"][0]).reshape(-1)]


class LightTwo(rl.TwoCubeScene):
    def __init__(self, episodes: list[int], dataset: Path = DATASET):
        rl.Scene.__init__(self, episodes, dataset)
        self.e1, self.e2 = first_state(episodes[0], dataset), first_state(episodes[1], dataset)
        self.expert_steps = 0
        self.env = _env("two")
        st.set_state2(self.env, self.e1, self.e2)
        self.target_xyz = [float(v) for v in np.asarray(self.e1["privileged_target_block_pos"][0]).reshape(-1)]


def make_scene(kind: str, episodes: list[int]) -> rl.Scene:
    return LightSingle(episodes) if kind == "single" else LightTwo(episodes)


def start_distance_ok(episodes: list[int], min_m: float = 0.08) -> bool:
    """A two-cube scene is usable when the two cubes and the target start far enough apart."""
    e1, e2 = first_state(episodes[0]), first_state(episodes[1])
    c1, c2 = np.asarray(e1["privileged_block_0_pos"][0])[:2], np.asarray(e2["privileged_block_0_pos"][0])[:2]
    t = np.asarray(e1["privileged_target_block_pos"][0])[:2]
    return min(float(np.linalg.norm(c1 - c2)), float(np.linalg.norm(c2 - t))) >= min_m


# ---------------------------------------------------------------------------------------------
# The staged loop: setup stages (rule policy and scripts), then the actor
# ---------------------------------------------------------------------------------------------
def placed_and_released(scene, raw: np.ndarray) -> bool:
    """The stop monitor of the closed-loop evaluation: the task check holds (cube within 4 cm of its target; in a
    two-cube scene, cube 1 on the target and cube 2 stacked) and the fingers are open. It reads the simulator, not the
    policy, so every policy (and the expert, as a reference) is stopped by the same rule."""
    return bool(raw[4] < rl.STABLE["closure_open"] and scene.task_check()["within_tolerance"])


def run_episode(kind: str, episodes: list[int], actor, stages: list | None = None, yaw: str = "none", noise: Noise | None = None,
                step_cap: int | None = None, cm_per_unit: float = cl.CM_PER_UNIT, monitor: bool = False) -> dict:
    """One rollout. ``actor(raw) -> (action, done)`` drives every step the router drives in the round 5 variant loop:
    all of them without stages, the steps after the hand-over with stages. Every visited state is stored with its raw
    observation, the expert label, the executed action and the source of that action.

    An actor with a ``see(raw)`` method gets every observation, setup steps included (the history of a recurrent or
    attention policy), before it is asked for an action.

    Stops: ``done`` (the actor says so after the hand-over, or, with ``monitor``, ``placed_and_released`` holds after at
    least one actor step; the actor's own flag is then ignored), ``step_cap`` (actor steps), ``setup_not_reached`` or
    ``setup_finished`` (the setup never handed over). After ``done`` the round 3 settling check gives ``stable_success``.
    """
    see = getattr(actor, "see", None)
    rl.install_stage13()
    scene = make_scene(kind, episodes)
    stages = stages or []
    cap = step_cap or STEP_CAP[kind]
    rows = {"raw": [], "other_cube": [], "expert": [], "executed": [], "source": [], "cube": []}
    context: dict = {}
    stage_i, steps_in_stage, script = 0, 0, None
    handed_over, handover_step, actor_steps = False, None, 0
    stop, t = None, 0
    while True:
        obs = scene.observe()
        scripted = None
        while scripted is None:                       # the script of the current stage, when its trigger holds
            if script is None:
                if stage_i >= len(stages) or not vl.triggered(stages[stage_i].get("until", {}), obs, steps_in_stage):
                    break
                script = [dict(s) for s in stages[stage_i].get("script", [])]
            while script:
                item = script[0]
                if item["op"] == "nudge":
                    d = obs.rec["cube_rel_gripper"]["delta_xyz"]
                    dx, dy = vl.offset_vector(item, obs, (-d[0], -d[1]), context)
                    scene.nudge_cube(obs.k or 1, [dx, dy])
                    obs = scene.observe()
                    script.pop(0)
                    continue
                if "_prim" not in item:
                    item["_prim"] = vl.PRIMITIVES[item["op"]](item, obs, cm_per_unit, context)
                action = item["_prim"].next(obs)
                if action is None:
                    script.pop(0)
                    continue
                scripted = action
                break
            if scripted is None:
                script, stage_i, steps_in_stage = None, stage_i + 1, 0

        raw = raw_from_record(obs.rec)
        label, done = expert_action(raw)
        if see is not None:
            see(raw)
        driver = stages[stage_i].get("driver", "rules") if stage_i < len(stages) else "router"
        by_actor = scripted is None and driver == "router"
        if by_actor and not handed_over:
            handed_over, handover_step = True, t
        if not handed_over and obs.phase == FINISHED:
            stop = "setup_finished"
        elif not handed_over and t >= SETUP_CAP[kind]:
            stop = "setup_not_reached"
        elif actor_steps >= cap:
            stop = "step_cap"
        if stop is not None:
            break

        if scripted is not None:
            executed, source = np.array(scripted, dtype=np.float64), SOURCES["injection_script" if handed_over else "setup_script"]
        elif by_actor:
            if monitor and actor_steps > 0 and placed_and_released(scene, raw):
                stop = "done"
                break
            action, actor_done = actor(raw)
            if actor_done and not monitor:
                stop = "done"
                break
            executed = noise.apply(action) if noise is not None else np.array(action, dtype=np.float64)
            source = SOURCES["actor"]
            actor_steps += 1
        else:
            rd = rl.rules_decision(obs.view)
            choice, move = rd["next_action"]["choice"], rd["move"]
            a, extras = scene.action(choice, move, obs, cm_per_unit)
            if yaw == "geometric" and choice in cn.YAW_ACTIONS and not extras.get("clearance"):
                a[3] = round(cn.yaw_target(obs.rec["cube_rel_gripper"]["yaw_rel_sym"]), 4)
            executed, source = np.array(a, dtype=np.float64), SOURCES["rules_after_handover" if handed_over else "setup_rules"]
        other = obs.other["cube"]["position_xyz"] if obs.other is not None else [np.nan] * 3
        for key, value in (("raw", raw), ("other_cube", other), ("expert", label), ("executed", executed), ("source", source), ("cube", obs.k or 1)):
            rows[key].append(value)
        scene.step([float(v) for v in executed])
        t += 1
        steps_in_stage += 1

    stable = None
    if stop == "done":
        _, stable = rl.settle(scene, lambda line: None, t)
    task = scene.task_check()
    n = len(rows["source"])
    return {"kind": kind, "episodes": list(episodes), "stop": stop, "steps": n, "handover_step": handover_step, "actor_steps": actor_steps,
            "stable_success": bool(stable and stable["stable_success"]), "within_tolerance": bool(task["within_tolerance"]),
            "cube_to_target_m": float(task.get("cube_to_target_m", task.get("cube_1_to_target_m"))),
            "raw": np.asarray(rows["raw"], dtype=np.float32).reshape(n, len(RAW_FIELDS)),
            "other_cube": np.asarray(rows["other_cube"], dtype=np.float32).reshape(n, 3),
            "expert": np.asarray(rows["expert"], dtype=np.float32).reshape(n, 5),
            "executed": np.asarray(rows["executed"], dtype=np.float32).reshape(n, 5),
            "source": np.asarray(rows["source"], dtype=np.int8), "cube": np.asarray(rows["cube"], dtype=np.int8)}


def angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))
