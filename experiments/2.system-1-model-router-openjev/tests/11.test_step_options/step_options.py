"""The step options of test 11, applied to the unchanged code of tests 8 and 9.

Test 9 offers the router the step sizes 1, 2, 5, 10 and 20 cm. One OGBench action unit moves the arm about 2.1 cm
per step, so 5, 10 and 20 cm all saturate at the same command. Test 11 offers 0.5, 1 and 2 cm instead: commands of
about 0.24, 0.48 and 0.95, none of them saturated. ``apply_new_ladder`` installs that change at run time and leaves
the source files of tests 8 and 9 as they are; without it the same scripts run the ladder of test 9.

What changes with the new ladder:

* the step options of the movement questions and the expected step (``extract_episode.STEP_SIZES``, the largest
  option that does not go past the remaining distance);
* the distances of the movement sentence and of the expected move, rounded to 0.5 cm instead of whole centimetres.
  With whole centimetres, 0.5 cm could never be the right answer. An axis counts as having something to move from
  0.25 cm on (it rounds to 0.5 cm), where it took 0.5 cm before;
* the decoding of the answers, which must accept "0.5 cm";
* setup 2 only: the clearance lift, which fired on a horizontal step of 5 cm or more. No such step exists any more,
  so "long" now reads the remaining distance on the axes of the move (5 cm or more), which is what that step meant.

What does not change: the goal, the situation text (whole centimetres), the next-action question, the phase rules
(they read the state words of the perception dict, not the rounded numbers), the action mapping and the stop rules.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
STAGE8 = TESTS / "8.test_episode_replay"
SETUP1 = TESTS / "9.test_closed_loop" / "1.classic_episode_setup"
SETUP2 = TESTS / "9.test_closed_loop" / "2.extended_episode_setup"
RECORDS_EXP5 = TESTS.parents[1] / "5.router-confidence-network" / "1.dataset" / "records"
for p in (SETUP2, SETUP1, STAGE8):
    sys.path.insert(0, str(p))

LADDERS = {"new": [0.5, 1, 2], "stage9": [1, 2, 5, 10, 20]}
LADDER_FOLDERS = {"new": "ladder-0.5-1-2", "stage9": "ladder-1-2-5-10-20"}


def half_cm(value_m: float) -> int | float:
    """Metres to centimetres rounded to 0.5, halves away from zero; whole values stay int so that they print as "2 cm"."""
    v = math.copysign(math.floor(abs(value_m) * 200 + 0.5) / 2, value_m)
    return int(v) if v == int(v) else v


def half_fields(rec: dict) -> dict:
    """The three view fields read by the movement sentence and the expected move, at 0.5 cm resolution."""
    return {"cube_rel_gripper_cm": [half_cm(v) for v in rec["cube_rel_gripper"]["delta_xyz"]],
            "target_rel_gripper_cm": [half_cm(v) for v in rec["target_rel_gripper"]["delta_xyz"]],
            "gripper_height_cm": half_cm(rec["gripper"]["position_xyz"][2])}


def parse_step(choice: str) -> int | float:
    """ "0.5 cm" -> 0.5, "2 cm" -> 2."""
    v = float(choice.split()[0])
    return int(v) if v == int(v) else v


def decode_movement(action: str, answers: dict) -> dict | None:
    """Same as closed_loop.decode_movement, with steps that may be fractional."""
    if "step_Z" in answers:
        sign = "+" if action == "lift the cube" else "-"
        return {"axes": "Z", "signs": {"Z": sign}, "steps_cm": {"Z": parse_step(answers["step_Z"]["choice"])}}
    if "axes" not in answers:
        return None
    axes = answers["axes"]["choice"]
    return {"axes": axes, "signs": {ax: answers[f"sign_{ax}"]["choice"][0] for ax in axes},
            "steps_cm": {ax: parse_step(answers[f"step_{ax}"]["choice"]) for ax in axes}}


def apply_new_ladder(two_cubes: bool = False) -> None:
    """Install the options 0.5, 1, 2 cm in the modules of tests 8 and 9 (in this process only)."""
    import closed_loop as cl
    import extract_episode as ee
    import test_episode_replay as ter

    ee.STEP_SIZES[:] = LADDERS["new"]                    # same list object in every module that imported it
    ter.STEP_OPTIONS.clear()
    ter.STEP_OPTIONS.update({f"{v} cm": f"move {v} cm along the axis" for v in ee.STEP_SIZES})
    base_request = ter.movement_request

    def movement_request(action: str, rec: dict):
        return base_request(action, {**rec, **rec["half_cm"]})

    def with_half(view: dict, rec: dict) -> dict:
        h = half_fields(rec)
        view["half_cm"] = h
        view["expected_move"] = ee.expected_move(view["phase"], h["cube_rel_gripper_cm"], h["target_rel_gripper_cm"], h["gripper_height_cm"])
        return view

    cl.decode_movement, cl.movement_request = decode_movement, movement_request
    base_view = cl.router_view
    cl.router_view = lambda state, wording="tuned": with_half(base_view(state, wording), state)
    if not two_cubes:
        return

    import stack_two_cubes as st

    st.decode_movement, st.movement_request = decode_movement, movement_request
    base_view_2 = st.router_view_2
    st.router_view_2 = lambda fingers, k, rec, other, place: with_half(base_view_2(fingers, k, rec, other, place), rec)

    def clearance(next_action: str, move: dict | None, fingers: str, rec: dict, other: dict) -> bool:
        """As in test 9, with "long" read from the remaining distance on the axes of the move."""
        if move is None or move["axes"] == "Z" or fingers == "holding" or next_action not in st.MOVE_ACTIONS:
            return False
        if 100 * rec["gripper"]["position_xyz"][2] >= st.CLEAR_HEIGHT_CM:
            return False
        delta = rec["cube_rel_gripper" if next_action == "move above the cube" else "target_rel_gripper"]["delta_xyz"]
        if max(100 * abs(delta["XY".index(ax)]) for ax in move["axes"]) < st.CLEAR_STEP_CM:
            return False
        return any(c["cube_rel_gripper"]["distance_xy"] <= st.STRADDLE_M for c in (rec, other))

    st.clearance = clearance
