"""The closed loop of round 3: one rollout in the simulator on top of the stage 13 code, with perturbations.

Everything below the router is the code of tests 9, 11, 12 and 13 of the OpenJev experiment, installed in this
process by ``rule_margin.apply_rule_margin("both", two_cubes=True)``: the step options 0.5 and 2 cm, the half-centimetre
rounding of the movement sentence, the wording ``two_options`` of the step and axes questions, the lift that aims at
12 cm and the carry that holds 12 cm. Two scenes share the loop:

* ``single``: one cube, from the stored first state of a dataset episode (test 9 setup 1);
* ``two``: two cubes stacked on one target, the arm, cube 1 and the target from one episode and cube 2 from another
  (test 9 setup 2, with its clearance lifts and centred descents).

At every step the router (OpenJev-4B, 4-bit) is asked the flat next-action question and, for a move, the movement
questions; its proposal and probabilities are stored whatever happens next. The action executed comes from the
**driver** (``router``: the proposal itself; ``rules``: the test 8 rule policy on the stage 13 geometry), unless an
**injection** of the perturbation plan is active, in which case the injected action is executed, or a **monitor**
(a trained network, test 14) is applied and asks for an intervention, in which case the rule policy stands in for the
computed path that does not exist yet. The source of every executed action is stored next to it, so a trajectory never
attributes a rules-driven or injected step to the router.

Injections (``INJECTIONS``): a sideways push then an early close, an off-centre close, a drop of the carried cube, a
teleport of the cube while the empty gripper approaches it, a sideways offset of the carried cube before the descent,
and repeated failed closes. Each has a trigger on the current state, a body (actions or a state change), a severity and
a record of what it did. Planned and actual injections are stored separately.

When the rules say the task is finished (or the router says so three times in a row, or the simulator success flag is
set), the loop goes on for a settling period without any router query: the fingers open, the gripper rises, the scene
settles, and the stable-completion checks are measured (gripper released and clear, cube within tolerance, motion
settled, upper cube supported for the stack). Those terminal states are stored too.

Written for the generator (``generate_rollouts.py``) and the closed loop of test 14; nothing here trains anything.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NET_DIR = HERE.parent
ROOT = NET_DIR.parents[1]
EXP = ROOT / "experiments" / "2.system-1-model-router-openjev"
TESTS = EXP / "tests"
STAGE8 = TESTS / "8.test_episode_replay"
SETUP1 = TESTS / "9.test_closed_loop" / "1.classic_episode_setup"
SETUP2 = TESTS / "9.test_closed_loop" / "2.extended_episode_setup"
TEST13 = TESTS / "13.test_rule_margin"
RECORD_FOLDERS = [STAGE8, STAGE8 / "holdout", NET_DIR / "1.dataset" / "records", HERE / "episodes" / "records"]


def ensure_hf_cache() -> None:
    """Point the Hugging Face cache at the one that holds OpenJev-4B when the environment points elsewhere."""
    home = Path.home() / ".cache" / "huggingface"
    model = "models--shenjunhao--OpenJev-4B"
    current = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", os.environ.get("HF_HOME", str(home)) + "/hub"))
    if not (current / model).exists() and (home / "hub" / model).exists():
        os.environ["HF_HOME"] = str(home)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(home / "hub")


ensure_hf_cache()
os.environ.setdefault("MUJOCO_GL", "egl")
for p in (NET_DIR, TEST13, SETUP2, SETUP1, STAGE8, EXP):
    sys.path.insert(0, str(p))
import confidence_net as cn  # noqa: E402
import rule_margin as rm  # noqa: E402  (test 13; imports question_wording of test 12 and step_options of test 11)
import closed_loop as cl  # noqa: E402
import extract_episode as ee  # noqa: E402
import stack_two_cubes as st  # noqa: E402
import test_episode_replay as ter  # noqa: E402
from check_simulator import DATASET, load_episode, make_env, set_state, sim_row  # noqa: E402
from episode_to_perception import build_state  # noqa: E402

FINISHED = cl.FINISHED
MOVE_ACTIONS = ter.MOVE_ACTIONS
SCHEMA = "v3"
OPEN_ACTION = [0.0, 0.0, 0.0, 0.0, -1.0]
CLOSE_ACTION = [0.0, 0.0, 0.0, 0.0, 1.0]
SEVERITIES = {"mild": 0.6, "moderate": 1.0, "severe": 1.5}
STALL_STEPS, FINISHED_PATIENCE = 12, 3
SETTLE = {"open_steps": 3, "lift_steps": 5, "hold_steps": 10, "lift_action": 0.95}
STABLE = {"closure_open": ee.CLOSURE_OPEN, "clear_m": 0.03, "at_target_m": 0.04, "settled_m": 0.002, "settled_steps": 5}
_INSTALLED = {"done": False}


def install_stage13() -> None:
    """Install tests 11, 12 (two_options) and 13 (both margin parts) in this process, once."""
    if not _INSTALLED["done"]:
        rm.apply_rule_margin("both", two_cubes=True)
        _INSTALLED["done"] = True


def geometry_record() -> dict:
    """The rule geometry every rollout and dataset of round 3 is labelled with."""
    return {"close_tolerance_m": ee.CLOSE_TOLERANCE_M, "above_xy_m": ee.ABOVE_XY_M, "high_from_cm": rm.HIGH_CM,
            "lift_target_cm": rm.LIFT_TARGET_CM, "carry_height_cm": rm.CARRY_HEIGHT_CM, "step_sizes_cm": list(ee.STEP_SIZES),
            "cm_per_unit": cl.CM_PER_UNIT, "finger_thresholds": {"closure_open": ee.CLOSURE_OPEN, "closure_shut": ee.CLOSURE_SHUT,
                                                                   "closure_vel": ee.CLOSURE_VEL, "command_close": ee.COMMAND_CLOSE},
            "stack": {"cube_side_m": st.CUBE_SIDE_M, "tolerance_xy_m": st.STACK_TOL_XY_M, "tolerance_z_m": st.STACK_TOL_Z_M,
                      "at_target_xy_m": st.STACK_AT_TARGET_XY_M},
            "two_cube_mapping": {"clear_height_cm": st.CLEAR_HEIGHT_CM, "clear_step_cm": st.CLEAR_STEP_CM, "straddle_m": st.STRADDLE_M,
                                 "centre_gain_per_step": st.CENTRE_GAIN_PER_STEP},
            "settle": dict(SETTLE), "stable": dict(STABLE)}


def records_path(episode: int) -> Path:
    for folder in RECORD_FOLDERS:
        p = folder / f"episode-{episode}_steps.json"
        if p.exists():
            return p
    raise FileNotFoundError(f"no stage 8 records for episode {episode} in {[str(f) for f in RECORD_FOLDERS]}")


def expert_cycle(episode: int) -> list[dict]:
    return [r for r in json.loads(records_path(episode).read_text())["records"] if r["in_scope"]]


def strip_inputs(d: dict) -> dict:
    """A perception dict without its ``inputs`` sub-dicts (raw copies of the values already stored)."""
    out = {}
    for k, v in d.items():
        if k == "inputs":
            continue
        if isinstance(v, dict):
            out[k] = strip_inputs(v)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out[k] = [strip_inputs(x) for x in v]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------------------------
class Router:
    """OpenJev-4B asked the flat question then the movement questions, as in tests 9 to 13."""

    def __init__(self, device: str = "cuda:0", execution_mode: str = "shared_prefix", microbatch: int = 8, model: str | None = None):
        import ask_openjev

        kwargs = {"model": model} if model else {}
        self.engine, self.load_seconds = ask_openjev.load_engine(device=device, execution_mode=execution_mode, **kwargs)
        self.engine.model.branch_microbatch_size = microbatch
        self.model_id = model or ask_openjev.q.HF_REPO_ID

    def predict(self, body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        res = self.engine.predict(body)
        return res, time.perf_counter() - t0

    def decide(self, view: dict, scene: "Scene") -> dict:
        out = {"next_action": None, "movement_answers": None, "movement_seconds": 0.0, "move": None}
        res, dt = self.predict({"state": view["state_text"], "questions": {"q": scene.q_flat}})
        a = res["answers"]["q"]
        out["next_action"] = {"choice": a["choice"], "p": round(a["probabilities"][a["choice"]], 4),
                              "probabilities": {k: round(v, 4) for k, v in a["probabilities"].items()},
                              "seconds": dt, "tokens": res["usage"]["executed_input_tokens"]}
        if a["choice"] in MOVE_ACTIONS:
            body, _ = scene.mod.movement_request(a["choice"], view)
            if body is not None:
                res2, dt2 = self.predict(body)
                out["movement_seconds"] = dt2
                out["movement_answers"] = {k: {"choice": v["choice"], "probabilities": {kk: round(vv, 4) for kk, vv in v["probabilities"].items()}}
                                           for k, v in res2["answers"].items()}
                out["move"] = scene.mod.decode_movement(a["choice"], res2["answers"])
        return out

    def warm_up(self, view: dict, scene: "Scene", n: int = 3) -> None:
        for _ in range(n):
            self.decide(view, scene)


def rules_decision(view: dict) -> dict:
    """The rule policy: the phase label and the expected move of the stage 13 geometry."""
    out = {"next_action": {"choice": view["phase"], "p": 1.0, "probabilities": None, "seconds": 0.0, "tokens": 0},
           "movement_answers": None, "movement_seconds": 0.0, "move": None}
    m = view["expected_move"]
    if view["phase"] in MOVE_ACTIONS and m is not None and m["axes"] is not None:
        out["move"] = {"axes": m["axes"], "signs": m["signs"], "steps_cm": m["steps_cm"]}
    return out


# ---------------------------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------------------------
class Observation:
    def __init__(self, row: dict, rec: dict, view: dict, other: dict | None = None, k: int | None = None,
                 cubes: dict | None = None, place: dict | None = None):
        self.row, self.rec, self.view, self.other, self.k, self.cubes, self.place = row, rec, view, other, k, cubes, place

    @property
    def fingers(self) -> str:
        return self.view["fingers"]

    @property
    def phase(self) -> str:
        return self.view["phase"]

    def context(self) -> dict:
        return cn.default_context(self.rec, two_cube=self.k is not None, handling_cube_2=self.k == 2)


class Scene:
    kind = ""
    mod = cl
    q_flat = ter.Q_FLAT

    def __init__(self, episodes: list[int], dataset: Path = DATASET):
        self.episodes = list(episodes)
        self.dataset = dataset

    def cube_qpos_index(self, k: int) -> int:
        """First qpos index of the free joint of cube k (1-based): position xyz then quaternion wxyz."""
        return 14 + 7 * (k - 1)

    def nudge_cube(self, k: int, delta_xy_m: list[float]) -> None:
        """External disturbance: teleport cube k sideways (the physics is then run forward without any command)."""
        import mujoco

        i = self.cube_qpos_index(k)
        self.env._data.qpos[i] += delta_xy_m[0]
        self.env._data.qpos[i + 1] += delta_xy_m[1]
        mujoco.mj_forward(self.env._model, self.env._data)
        self.env.pre_step()
        self.env.post_step()
        mujoco.mj_forward(self.env._model, self.env._data)

    def step(self, action: list[float]) -> dict:
        before = np.asarray(sim_row(self.env)["proprio_effector_pos"], dtype=float)
        t0 = time.perf_counter()
        self.env.step(np.array(action, dtype=float))
        dt = time.perf_counter() - t0
        after_row = sim_row(self.env)
        after = np.asarray(after_row["proprio_effector_pos"], dtype=float)
        return {"effector_delta_cm": [round(100 * float(v), 2) for v in (after - before)],
                "closure_after": round(float(np.asarray(after_row["proprio_gripper_opening"]).reshape(-1)[0]), 3),
                "contact_after": round(float(np.asarray(after_row["proprio_gripper_contact"]).reshape(-1)[0]), 3),
                "simulator_seconds": dt}

    def cube_positions(self) -> dict:
        row = sim_row(self.env)
        out = {"gripper": [float(v) for v in np.asarray(row["proprio_effector_pos"]).reshape(-1)],
               "closure": float(np.asarray(row["proprio_gripper_opening"]).reshape(-1)[0])}
        for k in range(1, self.n_cubes + 1):
            out[f"cube_{k}"] = [float(v) for v in np.asarray(row[f"privileged_block_{k - 1}_pos"]).reshape(-1)]
        return out


class SingleCubeScene(Scene):
    kind = "single"
    n_cubes = 1

    def __init__(self, episodes: list[int], dataset: Path = DATASET):
        super().__init__(episodes, dataset)
        self.expert = expert_cycle(episodes[0])
        self.data = load_episode(dataset, episodes[0], 0, max(r["step"] for r in self.expert), with_pixels=False)
        self.expert_steps = len(self.data["action"]) - 1
        self.env = make_env()
        set_state(self.env, self.data, 0)
        self.target_xyz = [float(v) for v in np.asarray(self.data["privileged_target_block_pos"][0]).reshape(-1)]

    def observe(self) -> Observation:
        row = sim_row(self.env)
        state = build_state(row, [0])
        view = cl.router_view(state)
        return Observation(row, state, view)

    def action(self, choice: str, move: dict | None, obs: Observation, cm_per_unit: float) -> tuple[list[float], dict]:
        return cl.to_action(choice, move, obs.fingers, cm_per_unit), {}

    def entry_extras(self, obs: Observation) -> dict:
        return {}

    def completion(self, obs: Observation) -> dict:
        return {"rules_finished": obs.phase == FINISHED, "simulator_success": bool(self.env._success)}

    def task_check(self) -> dict:
        p = self.cube_positions()
        d = float(np.linalg.norm(np.asarray(p["cube_1"]) - np.asarray(self.target_xyz)))
        dxy = float(np.hypot(*(np.asarray(p["cube_1"]) - np.asarray(self.target_xyz))[:2]))
        return {"cube_to_target_m": d, "cube_to_target_xy_m": dxy, "within_tolerance": d <= STABLE["at_target_m"], "supported": True}


class TwoCubeScene(Scene):
    kind = "two"
    n_cubes = 2
    mod = st
    q_flat = st.Q_FLAT_TWO

    def __init__(self, episodes: list[int], dataset: Path = DATASET):
        super().__init__(episodes, dataset)
        self.expert1, self.expert2 = expert_cycle(episodes[0]), expert_cycle(episodes[1])
        self.e1 = load_episode(dataset, episodes[0], 0, max(r["step"] for r in self.expert1), with_pixels=False)
        self.e2 = load_episode(dataset, episodes[1], 0, max(r["step"] for r in self.expert2), with_pixels=False)
        self.expert_steps = len(self.e1["action"]) + len(self.e2["action"]) - 2
        self.env = st.make_env2()
        st.set_state2(self.env, self.e1, self.e2)
        self.target_xyz = [float(v) for v in np.asarray(self.e1["privileged_target_block_pos"][0]).reshape(-1)]

    def observe(self) -> Observation:
        row, c1, c2 = st.perceive(self.env)
        place = st.placement(c1, c2)
        fingers = ee.finger_state(c1["gripper"], c1["cube_rel_gripper"]["state"] == "in_gripper" or c2["cube_rel_gripper"]["state"] == "in_gripper")
        k = st.current_cube(fingers, c1, c2, place)
        rec, other = (c1, c2) if k == 1 else (c2, c1)
        if fingers == "holding":
            st.carry_offset(rec)
        view = st.router_view_2(fingers, k, rec, other, place)
        return Observation(row, rec, view, other, k, {"1": c1, "2": c2}, place)

    def action(self, choice: str, move: dict | None, obs: Observation, cm_per_unit: float) -> tuple[list[float], dict]:
        lift_first = st.clearance(choice, move, obs.fingers, obs.rec, obs.other)
        centred = None
        if lift_first:
            action = st.to_action("lift the cube", {"axes": "Z", "signs": {"Z": "+"}, "steps_cm": {"Z": 2}}, obs.fingers, cm_per_unit)
        else:
            action = st.to_action(choice, move, obs.fingers, cm_per_unit)
            if obs.fingers == "closing" and choice in MOVE_ACTIONS:
                action[4] = 1.0
            if choice in ("lower the gripper onto the cube", "lower the cube onto the target") and move is not None:
                key = "cube_rel_gripper" if choice == "lower the gripper onto the cube" else "target_rel_gripper"
                dx, dy = obs.rec[key]["delta_xyz"][:2]
                centred = [max(-st.CENTRE_GAIN_PER_STEP, min(st.CENTRE_GAIN_PER_STEP, 100 * v / cm_per_unit)) for v in (dx, dy)]
                action[0], action[1] = round(centred[0], 4), round(centred[1], 4)
        return action, {"clearance": lift_first, "centred_descent": centred is not None and any(abs(v) > 0 for v in centred)}

    def entry_extras(self, obs: Observation) -> dict:
        return {"cubes": {"1": strip_inputs(obs.cubes["1"]), "2": strip_inputs(obs.cubes["2"])}, "current_cube": obs.k, "placement": obs.place}

    def completion(self, obs: Observation) -> dict:
        return {"rules_finished": obs.phase == FINISHED, "simulator_success": bool(self.env._success),
                "cube_1_placed": obs.place["placed_1"], "cube_2_stacked": obs.place["placed_2"]}

    def task_check(self) -> dict:
        p = self.cube_positions()
        c1, c2 = np.asarray(p["cube_1"]), np.asarray(p["cube_2"])
        d1 = float(np.linalg.norm(c1 - np.asarray(self.target_xyz)))
        side, height = float(np.hypot(*(c2 - c1)[:2])), float(c2[2] - c1[2])
        stacked = side <= st.STACK_TOL_XY_M and abs(height - st.CUBE_SIDE_M) <= st.STACK_TOL_Z_M
        return {"cube_1_to_target_m": d1, "cube_2_side_m": side, "cube_2_height_m": height,
                "within_tolerance": d1 <= STABLE["at_target_m"] and stacked, "supported": stacked}


def make_scene(kind: str, episodes: list[int], dataset: Path = DATASET) -> Scene:
    if kind == "single":
        return SingleCubeScene(episodes, dataset)
    if kind == "two":
        return TwoCubeScene(episodes, dataset)
    raise ValueError(f"unknown scene kind {kind!r}")


# ---------------------------------------------------------------------------------------------
# Injections
# ---------------------------------------------------------------------------------------------
def push_action(magnitude: float, angle: float, grip: float) -> list[float]:
    return [round(magnitude * math.cos(angle), 4), round(magnitude * math.sin(angle), 4), 0.0, 0.0, grip]


class Injection:
    """One perturbation: ``trigger(obs, t, rng)`` says whether it starts now; ``start`` returns the body."""

    name = ""

    def __init__(self, severity: float):
        self.severity = severity

    def trigger(self, obs: Observation, t: int, rng: np.random.Generator, started: dict) -> bool:
        raise NotImplementedError

    def start(self, obs: Observation, t: int, rng: np.random.Generator) -> dict:
        """{"actions": [...]} (executed one per step) and/or {"state": {"nudge_xy": [...]}} with ``details``."""
        raise NotImplementedError


class EarlyClose(Injection):
    """A sideways push then a close that starts too high: the fingers shut on nothing, catch the top edge or push the cube.

    The window is the gripper reference 2 to 4.5 cm above the cube centre: at the low end aligned fingers still catch the
    upper part of the 4 cm cube, at the high end they shut above it."""

    name = "early_close"
    DZ_M = (-0.045, -0.020)

    def trigger(self, obs, t, rng, started):
        dz = obs.rec["cube_rel_gripper"]["delta_xyz"][2]
        return obs.phase == "lower the gripper onto the cube" and self.DZ_M[0] <= dz <= self.DZ_M[1]

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        n_close = 4 + int(round(2 * self.severity))
        return {"actions": [push_action(0.5 * self.severity, angle, cl.GRIP_EMPTY)] + [CLOSE_ACTION] * n_close,
                "details": {"dz_cm": round(100 * obs.rec["cube_rel_gripper"]["delta_xyz"][2], 2), "push_angle_deg": round(math.degrees(angle), 1),
                            "push": round(0.5 * self.severity, 3), "close_steps": n_close}}


class OffcentreClose(Injection):
    """A sideways push at the close: the cube is no longer between the fingers when they shut."""

    name = "offcentre_close"

    def trigger(self, obs, t, rng, started):
        return obs.phase == "close the gripper on the cube" and obs.fingers == "open"

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        return {"actions": [push_action(0.7 * self.severity, angle, cl.GRIP_EMPTY)] + [CLOSE_ACTION] * 6,
                "details": {"push_angle_deg": round(math.degrees(angle), 1), "push": round(0.7 * self.severity, 3), "close_steps": 6}}


class Drop(Injection):
    """The fingers open while the cube is carried toward the target: the cube falls."""

    name = "drop"

    def __init__(self, severity: float, probability: float = 0.3):
        super().__init__(severity)
        self.probability = probability

    def trigger(self, obs, t, rng, started):
        return obs.fingers == "holding" and obs.phase == "move above the target" and rng.random() < self.probability

    def start(self, obs, t, rng):
        n = 2 + int(round(self.severity))
        return {"actions": [OPEN_ACTION] * n, "details": {"gripper_height_cm": obs.view["gripper_height_cm"], "open_steps": n,
                                                          "target_rel_gripper_cm": obs.view["target_rel_gripper_cm"]}}


class NudgeCube(Injection):
    """The cube is teleported sideways by 1 to 3 cm while the empty gripper approaches or descends onto it."""

    name = "nudge_cube"

    def __init__(self, severity: float, probability: float = 0.25):
        super().__init__(severity)
        self.probability = probability

    def trigger(self, obs, t, rng, started):
        if obs.fingers != "open" or obs.phase not in ("move above the cube", "lower the gripper onto the cube"):
            return False
        return obs.rec["cube_rel_gripper"]["distance_xy"] < 0.08 and rng.random() < self.probability

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        r = 0.015 * self.severity
        return {"state": {"nudge_xy": [r * math.cos(angle), r * math.sin(angle)]},
                "details": {"shift_cm": round(100 * r, 2), "angle_deg": round(math.degrees(angle), 1)}}


class TargetOffset(Injection):
    """The carried cube is pushed sideways just as the descent onto the target begins: a misaligned placement."""

    name = "target_offset"

    def trigger(self, obs, t, rng, started):
        return obs.fingers == "holding" and obs.phase == "lower the cube onto the target"

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        n = 1 + int(self.severity >= 1.4)
        return {"actions": [push_action(0.9 * self.severity, angle, cl.GRIP_CARRY)] * n,
                "details": {"push_angle_deg": round(math.degrees(angle), 1), "push": round(0.9 * self.severity, 3), "steps": n}}


class DescentDrift(Injection):
    """The carried cube drifts sideways while it is being lowered onto the target, below 7 cm: the descent ends off the
    target band and the policy has to decide between correcting low, lifting again or setting the cube down."""

    name = "descent_drift"

    def trigger(self, obs, t, rng, started):
        return obs.fingers == "holding" and obs.phase == "lower the cube onto the target" and obs.rec["gripper"]["position_xyz"][2] < 0.07

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        n = 1 + int(self.severity >= 1.0)
        return {"actions": [push_action(0.8 * self.severity, angle, cl.GRIP_CARRY)] * n,
                "details": {"push_angle_deg": round(math.degrees(angle), 1), "push": round(0.8 * self.severity, 3), "steps": n,
                            "gripper_height_cm": obs.view["gripper_height_cm"]}}


class RepeatedClose(Injection):
    """Several closes from a slightly wrong position, each followed by an opening: repeated failed attempts."""

    name = "repeated_close"

    def trigger(self, obs, t, rng, started):
        return obs.phase == "close the gripper on the cube" and obs.fingers == "open"

    def start(self, obs, t, rng):
        angle = rng.uniform(0, 2 * math.pi)
        cycles = 2 + int(round(self.severity))
        actions = [push_action(0.5 * self.severity, angle, cl.GRIP_EMPTY)]
        for _ in range(cycles):
            actions += [CLOSE_ACTION] * 4 + [OPEN_ACTION] * 3
        return {"actions": actions, "details": {"push_angle_deg": round(math.degrees(angle), 1), "push": round(0.5 * self.severity, 3), "cycles": cycles}}


INJECTIONS = {c.name: c for c in (EarlyClose, OffcentreClose, Drop, NudgeCube, TargetOffset, DescentDrift, RepeatedClose)}


def make_plan(names: list[str], severity: str) -> list[Injection]:
    s = SEVERITIES[severity]
    return [INJECTIONS[n](s) for n in names]


# ---------------------------------------------------------------------------------------------
# Settling and stable completion
# ---------------------------------------------------------------------------------------------
def settle(scene: Scene, log, t: int) -> tuple[list[dict], dict]:
    """Open, rise, wait; measure the checks. Returns the terminal entries and the stable-completion record."""
    entries: list[dict] = []
    positions: list[dict] = []
    plan = [("settle_open", OPEN_ACTION)] * SETTLE["open_steps"]
    plan += [("settle_lift", [0.0, 0.0, SETTLE["lift_action"], 0.0, -1.0])] * SETTLE["lift_steps"]
    plan += [("settle_hold", OPEN_ACTION)] * SETTLE["hold_steps"]
    for i, (source, action) in enumerate(plan):
        obs = scene.observe()
        entry = {"step": t + i, "time": float(scene.env._data.time), "success": bool(scene.env._success), **strip_inputs(obs.rec),
                 **scene.entry_extras(obs), "router": {k: v for k, v in obs.view.items() if k not in ("state_text", "situation")},
                 "settle": True, "labels": None}
        realized = scene.step(action)
        entry["action"] = {"values": action, "source": source, "applied_choice": None, "applied_move": None}
        entry["realized"] = realized
        entries.append(entry)
        positions.append(scene.cube_positions())
    final = scene.observe()
    check = scene.task_check()
    pos = scene.cube_positions()
    tail = positions[-STABLE["settled_steps"]:]
    motion = max(float(np.linalg.norm(np.asarray(a[f"cube_{k}"]) - np.asarray(b[f"cube_{k}"])))
                 for a, b in zip(tail, tail[1:]) for k in range(1, scene.n_cubes + 1)) if len(tail) > 1 else 0.0
    gripper = np.asarray(pos["gripper"])
    clear = min(float(np.linalg.norm(gripper - np.asarray(pos[f"cube_{k}"]))) for k in range(1, scene.n_cubes + 1))
    record = {"released": pos["closure"] < STABLE["closure_open"], "clear": clear >= STABLE["clear_m"], "clear_m": round(clear, 4),
              "within_tolerance": bool(check["within_tolerance"]), "settled": motion <= STABLE["settled_m"], "motion_m": round(motion, 5),
              "supported": bool(check["supported"]), "simulator_success_after": bool(scene.env._success), "task": check,
              "rules_finished_after": final.phase == FINISHED}
    record["stable_success"] = bool(record["released"] and record["clear"] and record["within_tolerance"] and record["settled"] and record["supported"])
    log(f"  settle: released {record['released']} clear {record['clear']} ({100 * clear:.1f} cm) within tolerance {record['within_tolerance']} "
        f"settled {record['settled']} ({1000 * motion:.2f} mm) supported {record['supported']} -> stable_success {record['stable_success']}")
    return entries, record


# ---------------------------------------------------------------------------------------------
# One rollout
# ---------------------------------------------------------------------------------------------
def run_rollout(spec: dict, router: Router | None, out_dir: Path, monitor=None, monitor_mode: str = "shadow",
                yaw: str = "geometric", cm_per_unit: float = cl.CM_PER_UNIT, dataset: Path = DATASET, quiet: bool = False) -> dict:
    """Run one rollout described by a manifest entry and write <out_dir>/<id>/<id>.{json,log}.

    ``spec``: id, split, kind (single | two), episodes, driver (router | rules), plan (list of injection names), severity,
    seed, optional max_steps. ``monitor``: an object with reset / judge / update (confidence_net.Predictor or
    history_net.HistoryPredictor); in ``apply`` mode an intervention hands the step to the rule policy (the stand-in for
    the computed path), in ``shadow`` mode the judgement is only stored.
    """
    install_stage13()
    rid = spec["id"]
    run_dir = out_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    partial = run_dir / ".partial"
    partial.write_text(datetime.datetime.now().isoformat(timespec="seconds"))
    log_file = (run_dir / f"{rid}.log").open("w")

    def log(line: str = "") -> None:
        if not quiet:
            print(line)
        log_file.write(line + "\n")
        log_file.flush()

    t_start = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    scene = make_scene(spec["kind"], spec["episodes"], dataset)
    rng = np.random.default_rng(int(spec["seed"]))
    plan = make_plan(spec.get("plan", []), spec.get("severity", "moderate"))
    driver = spec["driver"]
    yaw = spec.get("yaw", yaw)   # the manifest fixes the yaw command per rollout; the argument is the fallback
    if driver == "router" and router is None:
        raise ValueError(f"{rid}: driver router needs a loaded router")
    max_steps = spec.get("max_steps") or max(250 if scene.kind == "single" else 400, 3 * scene.expert_steps)
    log(f"Round 3 rollout {rid}: {scene.kind} scene, episodes {spec['episodes']}, driver {driver}, plan {spec.get('plan', [])} "
        f"({spec.get('severity', 'moderate')}), seed {spec['seed']}, router {'on' if router else 'off'}, monitor "
        f"{'none' if monitor is None else monitor_mode}, yaw {yaw}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"geometry: {json.dumps(geometry_record())}")
    log(f"stop at {max_steps} steps, after {STALL_STEPS} unchanged steps, or after {FINISHED_PATIENCE} executed 'finished' answers")
    if monitor is not None:
        monitor.reset()

    states: list[dict] = []
    injections_actual: list[dict] = []
    pending = list(plan)
    active: dict | None = None
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    attempts, prev_fingers = 0, None
    first_close_yaw = None
    completion_at_stop = None
    t = 0
    log("\n" + "=" * 120 + "\nper step: [cube] fingers, rule label | proposal p | move | labels | source a=action | realized move (cm), closure, contact\n" + "=" * 120)
    while True:
        # state changes of an injection are applied before the observation of this step
        obs = scene.observe()
        injection_event = None
        if active is None and pending:
            cand = pending[0]
            if cand.trigger(obs, t, rng, {}):
                body = cand.start(obs, t, rng)
                pending.pop(0)
                record = {"name": cand.name, "step": t, "severity": cand.severity, **body.get("details", {})}
                if "state" in body:
                    scene.nudge_cube(obs.k or 1, body["state"]["nudge_xy"])
                    record["kind"] = "state"
                    injection_event = record
                    obs = scene.observe()
                    log(f"  >>> injection {cand.name} at step {t} (state change): {body.get('details')}")
                if body.get("actions"):
                    active = {"name": cand.name, "actions": list(body["actions"]), "started": t, "n": len(body["actions"])}
                    record["kind"] = "actions"
                    record["steps"] = len(body["actions"])
                    log(f"  >>> injection {cand.name} starts at step {t} for {len(body['actions'])} steps: {body.get('details')}")
                injections_actual.append(record)
        view = obs.view
        entry = {"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **strip_inputs(obs.rec),
                 **scene.entry_extras(obs), "router": view, "injection_event": injection_event, "timing": {}}   # view: the proposal is added below
        completion = scene.completion(obs)
        entry["completion"] = completion
        if t == 0:
            log("  state:\n" + "\n".join("  | " + ln for ln in view["state_text"].splitlines()))
        if view["fingers"] == "closing" and prev_fingers not in ("closing", "holding"):
            attempts += 1
            if first_close_yaw is None:
                first_close_yaw = view["yaw_rel_sym_deg"]
        prev_fingers = view["fingers"]
        if completion["rules_finished"]:
            stop = "finished"
        elif t >= max_steps:
            stop = "step_cap"
        elif active is None and view["situation"] == previous_text:
            stalled += 1
            if stalled >= STALL_STEPS:
                stop = "stalled"
        else:
            stalled = 0
        previous_text = view["situation"]
        if stop is not None:
            entry["labels"] = None
            states.append(entry)
            completion_at_stop = completion
            log(f"[step {t}] {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break

        # the router proposes (always, when loaded), the driver or the injection executes
        t0 = time.perf_counter()
        proposal = router.decide(view, scene) if router is not None else None
        labels, score = None, None
        if proposal is not None:
            choice = proposal["next_action"]["choice"]
            if choice == view["phase"] and proposal["movement_answers"] is not None and view["expected_move"] is not None:
                score = ter.score_movement({k: {"choice": v["choice"]} for k, v in proposal["movement_answers"].items()}, view["expected_move"])
            labels = cn.labels_from_score(choice == view["phase"], score)
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = \
                proposal["next_action"], proposal["movement_answers"], proposal["move"], score
        else:
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = None, None, None, None
        entry["labels"] = labels

        judgement = None
        if monitor is not None and proposal is not None:
            t_net = time.perf_counter()
            ctx = obs.context()
            observation = cn.build_observation(obs.rec, view["fingers"], SCHEMA, ctx)
            features = np.concatenate([observation, cn.build_router_block(proposal["next_action"], proposal["movement_answers"], SCHEMA)])
            judgement = monitor.judge(features)
            judgement["seconds"] = time.perf_counter() - t_net
            judgement["rule_flag"] = labels["flag"]
            entry["network"] = judgement

        if active is not None:
            action, source = list(active["actions"].pop(0)), f"injection:{active['name']}"
            applied_choice, applied_move = None, None
            entry["injection_step"] = {"name": active["name"], "index": active["n"] - len(active["actions"]) - 1, "of": active["n"]}
            extras = {}
            if not active["actions"]:
                active = None
        else:
            intervened = bool(monitor is not None and monitor_mode == "apply" and judgement is not None and judgement["intervene"])
            if driver == "router" and not intervened:
                applied_choice, applied_move, source = proposal["next_action"]["choice"], proposal["move"], "router"
            else:
                rd = rules_decision(view)
                applied_choice, applied_move = rd["next_action"]["choice"], rd["move"]
                source = "rules (stand-in for the computed path)" if intervened else "rules"
            action, extras = scene.action(applied_choice, applied_move, obs, cm_per_unit)
            if applied_choice in cn.YAW_ACTIONS and not extras.get("clearance"):
                if yaw == "geometric" or (yaw == "network" and (judgement is None or source != "router")):
                    action[3] = round(cn.yaw_target(obs.rec["cube_rel_gripper"]["yaw_rel_sym"]), 4)
                elif yaw == "network":
                    action[3] = round(judgement["yaw"], 4)
            finished_answers = finished_answers + 1 if (applied_choice == FINISHED and source == "router") else 0
        entry["action"] = {"values": action, "source": source, "applied_choice": applied_choice, "applied_move": applied_move, **extras}
        realized = scene.step(action)
        entry["realized"] = realized
        entry["timing"] = {"next_action_seconds": proposal["next_action"]["seconds"] if proposal else 0.0,
                           "movement_seconds": proposal["movement_seconds"] if proposal else 0.0,
                           "network_seconds": judgement["seconds"] if judgement else 0.0,
                           "simulator_seconds": realized.pop("simulator_seconds"), "step_seconds": time.perf_counter() - t0}
        states.append(entry)
        if monitor is not None:
            monitor.update(cn.build_observation(obs.rec, view["fingers"], SCHEMA, obs.context()), action)

        if proposal is not None:
            ok = "OK   " if proposal["next_action"]["choice"] == view["phase"] else "WRONG"
            ans = f"{ok} {proposal['next_action']['choice']!r} p={proposal['next_action']['p']:.2f}"
            lab = " ".join(k for k in ("na_wrong", "axes_wrong", "sign_wrong", "overshoot", "short") if labels[k]) or "-"
            mv = proposal["move"]
            move_txt = "-" if mv is None else mv["axes"] + " " + " ".join(f"{ax}{mv['signs'][ax]}{mv['steps_cm'][ax]}" for ax in mv["signs"])
        else:
            ans, lab, move_txt = "(router off)", "-", "-"
        net_txt = "" if judgement is None else f" | net {judgement['score']:.2f}{' INTERVENE' if judgement['intervene'] else ''}"
        cube_txt = f"cube {obs.k} " if obs.k else ""
        log(f"[step {t:>3}] {cube_txt}{view['fingers']:<12} {view['phase']:<32} | {ans} | {move_txt:<12} | {lab:<10}{net_txt} | {source:<12} a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
        if finished_answers >= FINISHED_PATIENCE:
            stop = "router_finished"
            completion_at_stop = completion
            log(f"  stop ({stop}): {finished_answers} 'finished' answers executed in a row while the rules say {view['phase']!r}")
            t += 1
            final = scene.observe()
            entry = {"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **strip_inputs(final.rec),
                     **scene.entry_extras(final), "router": dict(final.view), "injection_event": None, "timing": {}, "labels": None,
                     "completion": scene.completion(final)}
            states.append(entry)
            break
        t += 1

    # settling and the stable-completion checks when the task looks done
    stable = None
    if stop in ("finished", "router_finished") or completion_at_stop.get("simulator_success"):
        settle_entries, stable = settle(scene, log, states[-1]["step"] + 1)
        states += settle_entries
    for s in states:
        s["router"].pop("state_text", None)

    judged = [s for s in states if s.get("labels")]
    sources = {}
    for s in states:
        if "action" in s:
            src = s["action"]["source"].split(":")[0].split(" ")[0]
            sources[src] = sources.get(src, 0) + 1
    summary = {"stop_reason": stop, "steps": max(s["step"] for s in states if not s.get("settle")), "expert_steps": scene.expert_steps,
               "completion_at_stop": completion_at_stop, "stable": stable, "stable_success": bool(stable and stable["stable_success"]),
               "injections_planned": spec.get("plan", []), "injections_actual": injections_actual, "plan_left": [p.name for p in pending],
               "grasp_attempts": attempts, "yaw_offset_at_first_close_deg": first_close_yaw, "judged_steps": len(judged),
               "executed_sources": sources,
               "router_flag": sum(s["labels"]["flag"] for s in judged), "router_na_wrong": sum(s["labels"]["na_wrong"] for s in judged),
               "router_short": sum(s["labels"]["short"] for s in judged),
               "fingers_count": {f: sum(s["router"]["fingers"] == f for s in states) for f in cn.FINGER_STATES},
               "task": scene.task_check(), "wall_seconds": round(time.perf_counter() - t_start, 1),
               "step_ms_mean": round(1000 * float(np.mean([s["timing"]["step_seconds"] for s in states if s.get("timing", {}).get("step_seconds")])), 0)
               if any(s.get("timing", {}).get("step_seconds") for s in states) else None}
    if monitor is not None:
        net = [s["network"] for s in states if s.get("network")]
        summary["monitor"] = {"mode": monitor_mode, "judged": len(net), "interventions": sum(j["intervene"] for j in net),
                              "intervened_steps": [s["step"] for s in states if s.get("network", {}).get("intervene")],
                              "network_ms_mean": round(1000 * float(np.mean([j["seconds"] for j in net])), 2) if net else None}
    log("\n--- summary ---")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    out = {"id": rid, "spec": spec, "generated": stamp, "schema": SCHEMA, "scene": scene.kind, "episodes": spec["episodes"],
           "driver": driver, "policy_note": "the router is asked at every step; the executed action's source is stored per step "
                                            "(router, rules, injection:<name>, rules (stand-in for the computed path), settle_*)",
           "router_model": router.model_id if router else None, "question_wording": rm.qw.wording_record(rm.WORDING),
           "rule_margin": rm.margin_record("both"), "geometry": geometry_record(), "yaw_option": yaw,
           "monitor": {"mode": monitor_mode, "run": str(getattr(monitor, "run_dir", "")), "kind": type(monitor).__name__} if monitor is not None else None,
           "goal": st.GOAL_TWO if scene.kind == "two" else ee.GOALS["tuned"], "actions": ee.ACTIONS,
           "stop_rules": {"max_steps": max_steps, "stall_steps": STALL_STEPS, "finished_patience": FINISHED_PATIENCE},
           "mapping": {"cm_per_unit": cm_per_unit, "action_meaning": cl.ACTION_MEANING},
           "summary": summary, "states": states}
    (run_dir / f"{rid}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {run_dir / (rid + '.json')} in {summary['wall_seconds']} s")
    log_file.close()
    partial.unlink(missing_ok=True)
    return out
