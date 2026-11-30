#!/usr/bin/env python3
"""Setup 2 of the closed-loop test: two cubes, both to be placed on one target, the second on top of the first.

The scene mixes two dataset episodes: the arm, cube 1 and the target come from the stored first state of one episode
(42 by default), cube 2 from the first state of another (43 by default). The loop of setup 1 runs unchanged: at every
step the simulator state becomes a situation text, the policy answers the next-action question (the same nine options)
and, for a move, the movement questions, the answers become one OGBench action, the simulator executes it.

What setup 2 adds:

- the perception dict is built once per cube (cube 1 with the target area, cube 2 with the top of cube 1 as target);
- the rules pick the cube to handle now: cube 1 until it is placed and let go, then cube 2; "the cube" and "the
  target" in the goal, the situation and the options mean that cube and where it must go;
- the goal and the situation text say that there are two cubes, where each one is, which one is handled now;
- "rests on the table" becomes "rests there" (the table for cube 1, the top of cube 1 for cube 2);
- a clearance rule in the action mapping: an empty gripper that is low and straddles a cube lifts straight up before a
  long horizontal move, so that it does not drag the placed cube away (the single-cube task ended at the release).

Policies: openjev (the router) and rules (the labels themselves). Writes runs/<timestamp>_episodes-<a>-<b>_<policy>/
with the JSON (one entry per visited state: perception dicts of both cubes, situation text, answers, OGBench action,
realized move), the log and the frames.

    MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/stack_two_cubes.py --policy rules      (from the test 9 folder)
    MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/stack_two_cubes.py --policy openjev
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
SETUP1 = HERE.parent / "1.classic_episode_setup"
STAGE8 = HERE.parents[1] / "8.test_episode_replay"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SETUP1))
sys.path.insert(0, str(STAGE8))
from check_simulator import DATASET, load_episode, sim_row  # noqa: E402
from closed_loop import (ACTION_MEANING, CM_PER_UNIT, FINISHED, decode_movement, deviation_cm,  # noqa: E402
                         path_length_cm, to_action)
from episode_to_perception import (CAMERA_FRONT_PIXELS, CONVENTIONS, build_state, relative_pose,  # noqa: E402
                                   target_rel_gripper_state)
from extract_episode import (ACTIONS, FINGER_TEXT, HEIGHT_TEXT, HIGH_CM, OPENING_EMPTY_TEXT, STEP_SIZES, cm, cm3,  # noqa: E402
                             disp, expected_move, finger_state, reach_of, vertical)
from test_episode_replay import DESCRIPTIONS, MOVE_ACTIONS, movement_request, score_movement  # noqa: E402

CUBE_SIDE_M = 0.04        # the cubes are 4 cm on a side (half extent 0.02 in the MuJoCo model)
STACK_TOL_XY_M = 0.02     # cube 2 counts as stacked when within this of cube 1 sideways ...
STACK_TOL_Z_M = 0.01      # ... and within this of cube 1's top in height
STACK_AT_TARGET_XY_M = 0.015  # cube 2 reads "on the target" (release allowed) only within this of the stack sideways
CENTRE_GAIN_PER_STEP = 0.5    # a lowering move also closes the sideways offset to its object: at most this action (about 1 cm) per step
CLEAR_HEIGHT_CM = 7       # an empty gripper below this height, straddling a cube, lifts before a long horizontal move
CLEAR_STEP_CM = 5         # "long": a horizontal step of this size or more
STRADDLE_M = 0.03         # a cube within this sideways distance is straddled

GOAL_TWO = (
    "Pick up the two cubes with the gripper, one at a time, and stack them on the target: first cube 1 on the "
    "target, then cube 2 on top of cube 1. The gripper points down and reaches the cubes and the target from "
    "above. The situation names the cube to handle now; in the rules and in the actions, 'the cube' is that cube "
    "and 'the target' is where it must go: the target area for cube 1, the top of cube 1 for cube 2. Rules for the "
    "next action, checked in this order. First, if both cubes are placed and the gripper is fully open and holds "
    "nothing, the task is finished. Second, if the gripper is closed and holds nothing, the only possible action is "
    "to open the gripper, whatever its position: a closed empty gripper can neither grasp nor carry. Then, while the "
    "gripper is open and holds nothing: if the cube is between its fingers, close the gripper on the cube; if the "
    "gripper is directly above the cube, lower the gripper onto the cube; otherwise move the gripper directly above "
    "the cube, keeping its height. Finally, while the gripper holds the cube: if the cube is on the target and rests "
    "there, release the cube; if the gripper is above the target, lower the cube onto the target; if the gripper is "
    "not high, lift the cube straight up; otherwise move the gripper above the target, keeping its height."
)
DESCRIPTIONS_TWO = {
    **DESCRIPTIONS,
    "lower the cube onto the target": "the gripper holds the cube above the target: move it straight down until the cube rests there",
    "release the cube": "the cube is on the target and rests there: open the fingers to let go of it",
    "nothing, the task is finished": "both cubes are placed on the target, one on the other, and the gripper holds nothing",
}
Q_FLAT_TWO = {"type": "choice", "instructions": "What should the robot do next?", "criteria": {a: DESCRIPTIONS_TWO[a] for a in ACTIONS}}


# ---------------------------------------------------------------------------------------------
# Simulator with two cubes
# ---------------------------------------------------------------------------------------------
def make_env2():
    """The two-cube env in data-collection mode, 224 x 224 frames, no self-reset; same visual settings as setup 1."""
    from ogbench.manipspace.envs.cube_env import CubeEnv

    env = CubeEnv(env_type="double", mode="data_collection", ob_type="pixels", terminate_at_goal=False,
                  visualize_info=False, pixel_transparent_arm=False, width=224, height=224)
    env.reset(seed=0)
    return env


def set_state2(env, e1: dict, e2: dict) -> None:
    """Arm, gripper, cube 1 and target from the first state of episode e1; cube 2 from the first state of episode e2."""
    import mujoco

    d = env._data
    d.qpos[:14], d.qvel[:14] = e1["qpos"][0][:14], e1["qvel"][0][:14]
    d.qpos[14:21], d.qvel[14:20] = e1["qpos"][0][14:21], e1["qvel"][0][14:20]
    d.qpos[21:28], d.qvel[20:26] = e2["qpos"][0][14:21], 0.0
    d.ctrl[:] = e1["control"][0]
    target = np.asarray(e1["privileged_target_block_pos"][0], dtype=float)
    for i, pos in ((0, target), (1, target + [0.0, 0.0, CUBE_SIDE_M])):
        d.mocap_pos[env._cube_target_mocap_ids[i]] = pos
        d.mocap_quat[env._cube_target_mocap_ids[i]] = [1.0, 0.0, 0.0, 0.0]
    env._target_block = 0
    mujoco.mj_forward(env._model, d)
    env.pre_step()
    env.post_step()
    mujoco.mj_forward(env._model, d)


def perceive(env) -> tuple[dict, dict, dict]:
    """(row, cube 1 dict with the target area, cube 2 dict with the top of cube 1 as target)."""
    row = sim_row(env)
    stack = np.asarray(row["privileged_block_0_pos"], dtype=float) + [0.0, 0.0, CUBE_SIDE_M]
    c1 = build_state({**row, "privileged_target_block": 0}, [0, 1])
    c2 = build_state({**row, "privileged_target_block": 1, "privileged_target_block_pos": stack,
                      "privileged_target_block_yaw": row["privileged_block_0_yaw"]}, [0, 1])
    return row, c1, c2


# ---------------------------------------------------------------------------------------------
# Rules for two cubes
# ---------------------------------------------------------------------------------------------
def placement(c1: dict, c2: dict) -> dict:
    """Where each cube is: placed 1 = on the target area, resting on the table; placed 2 = stacked on cube 1."""
    z1, z2 = c1["cube"]["position_xyz"][2], c2["cube"]["position_xyz"][2]
    p1, p2 = np.asarray(c1["cube"]["position_xyz"]), np.asarray(c2["cube"]["position_xyz"])
    stacked = (math.hypot(*(p2 - p1)[:2]) <= STACK_TOL_XY_M and abs(z2 - (z1 + CUBE_SIDE_M)) <= STACK_TOL_Z_M)
    xy2 = math.hypot(*(p2 - p1)[:2])
    on_stack = (z2 - (z1 + CUBE_SIDE_M)) <= STACK_TOL_Z_M and xy2 <= STACK_AT_TARGET_XY_M
    at_target_2 = xy2 <= STACK_AT_TARGET_XY_M and abs(z2 - (z1 + CUBE_SIDE_M)) <= 0.04
    c2["target_rel_cube"]["at_target"] = bool(at_target_2)   # tighter than the JSON's 4 cm ball: a cube 2 cm off tips over
    return {
        "placed_1": bool(c1["target_rel_cube"]["at_target"] and c1["cube"]["state"] == "on_table"),
        "placed_2": bool(stacked and at_target_2),
        "stacked": bool(stacked),
        "resting_1": c1["cube"]["state"] == "on_table",
        "resting_2": bool(c2["cube"]["state"] == "on_table" or on_stack),
        "cube2_to_stack_cm": round(100 * float(np.linalg.norm(p2 - (p1 + [0, 0, CUBE_SIDE_M]))), 2),
        "cube1_to_target_cm": round(100 * c1["target_rel_cube"]["distance"], 2),
    }


def current_cube(fingers: str, c1: dict, c2: dict, place: dict) -> int:
    """Cube 1 until it is placed and let go; cube 2 afterwards (cube 1 again if it leaves the target). A cube the
    gripper holds, or is closing on, is the cube to handle whatever the placement flags say."""
    if fingers in ("holding", "closing"):
        held = c1["gripper"]["held_block"]
        if held is not None:
            return 1 if held == 0 else 2
        if c2["cube_rel_gripper"]["state"] == "in_gripper" and c1["cube_rel_gripper"]["state"] != "in_gripper":
            return 2
        if c1["cube_rel_gripper"]["state"] == "in_gripper":
            return 1
    if not place["placed_1"]:
        return 1
    if fingers != "open" and c1["cube_rel_gripper"]["state"] == "in_gripper" and not place["placed_2"]:
        return 1   # the gripper is still engaged with cube 1 (setting it down, releasing it): its release goes on until the fingers are open
    return 2


def reach_of_2(rec: dict) -> str:
    """reach_of of test 8, plus: a cube whose centre is above the gripper reference (up to 3 cm) and within 1 cm sideways
    reads 'between' (the fingers are around its lower half); test 8 reads 'away' there, with nothing to move."""
    reach = reach_of(rec)
    dx, dy, dz = rec["cube_rel_gripper"]["delta_xyz"]
    if reach == "away" and max(abs(dx), abs(dy)) <= 0.01 and 0 < dz <= 0.03:
        return "between"
    return reach


def carry_offset(rec: dict) -> None:
    """While the cube is held, measure the offset to the target from the cube itself: the gripper moves the cube."""
    cube, g_yaw = rec["cube"]["position_xyz"], rec["gripper"]["yaw"]
    target, t_yaw = rec["target"]["position_xyz"], rec["target"]["yaw"]
    rel = relative_pose(cube, g_yaw, target, t_yaw)
    rec["target_rel_gripper"] = {**rel, "state": target_rel_gripper_state(rel["distance"], rel["distance_xy"]), "measured_from": "held cube"}


def phase_of_2(fingers: str, rec: dict, resting: bool, both_placed: bool) -> str:
    """The test 8 rules for the cube to handle now; 'rests there' replaces 'rests on the table'."""
    at_target = rec["target_rel_cube"]["at_target"]
    trg = rec["target_rel_gripper"]["state"]
    high = rec["gripper"]["height_state"] == "high"
    if fingers == "holding":
        if at_target and resting:
            return "release the cube"
        if trg == "above_target" or at_target:   # inside the target ball but off its centre: set the cube down, do not lift again
            return "lower the cube onto the target"
        if not high:
            return "lift the cube"
        return "move above the target"
    if fingers == "opening":
        return "release the cube" if at_target else "open the gripper"
    if fingers == "closed_empty":
        return "open the gripper"
    if fingers == "closing":
        return "close the gripper on the cube"
    if both_placed:
        return FINISHED
    reach = reach_of_2(rec)
    if reach == "between":
        return "close the gripper on the cube"
    if reach == "above":
        return "lower the gripper onto the cube"
    return "move above the cube"


def cube_overview(k: int, c: dict, place: dict, held: bool) -> str:
    """One clause on where cube k is: placed, resting elsewhere, held by the gripper, or lifted."""
    if k == 1:
        if place["placed_1"]:
            return "cube 1 is on the target, resting on the table"
        if held:
            return "cube 1 is held by the gripper"
        return "cube 1 rests on the table, not on the target" if place["resting_1"] else "cube 1 is lifted off the table"
    if place["placed_2"]:
        return "cube 2 is placed on top of cube 1"
    if held:
        return "cube 2 is held by the gripper"
    if c["cube"]["state"] == "on_table":
        return "cube 2 rests on the table, not placed"
    return "cube 2 is lifted"


def situation_text_2(fingers: str, k: int, rec: dict, other: dict, place: dict, d_cube, d_target, gz: int, cz: int) -> str:
    """The test 8 situation template for the cube to handle now, with a two-cube overview after the height sentence."""
    at_target = rec["target_rel_cube"]["at_target"]
    resting = place["resting_1"] if k == 1 else place["resting_2"]
    support = "the table" if k == 1 or rec["cube"]["state"] == "on_table" else "cube 1"
    finger_text = OPENING_EMPTY_TEXT if fingers == "opening" and not at_target else FINGER_TEXT[fingers]
    stack_cm = cm(place_stack_height(rec, other, k))
    target_words = "the target area" if k == 1 else f"the top of cube 1, {stack_cm} cm above the table"
    held = fingers == "holding"
    # the two-cube overview opens the text (wording test: in that position the transitional states keep their test 8 answers);
    # no sentence on the other cube's distance (it drew moves and closes during the opening and closing states)
    s = [f"There are two cubes: {cube_overview(1, rec if k == 1 else other, place, held and k == 1)}; "
         f"{cube_overview(2, rec if k == 2 else other, place, held and k == 2)}. "
         f"The cube to handle now is cube {k}; its target is {target_words}.",
         finger_text, f"The gripper is {gz} cm above the table, {HEIGHT_TEXT[rec['gripper']['height_state']]}."]
    too_low = (fingers == "holding" and rec["gripper"]["height_state"] != "high"
               and rec["target_rel_gripper"]["state"] != "above_target" and not at_target)
    if too_low:   # wording test: any further sentence on the cube draws "move above the target" (lift 2 of 5 with them, 5 of 5 without)
        s.append("It is too low to carry the cube. The only possible action is to lift the cube straight up: it cannot be "
                 "carried until the gripper is high.")
        return " ".join(s)
    if fingers == "holding":
        s.append(f"The cube is still resting on {support}." if resting
                 else f"The cube is lifted, its base {max(cz - 2, 0)} cm above the table.")
        xy = {"X": d_target[0], "Y": d_target[1]}
        if rec["target_rel_gripper"]["state"] == "above_target":
            s.append(f"The gripper is above the target, {abs(d_target[2])} cm higher than it"
                     + (f", offset by {disp(xy)}" if disp(xy) else "") + ".")
        elif not too_low:
            s.append((f"To be above the target, the gripper must move {disp(xy)}; " if disp(xy)
                      else "The gripper is over the target; ") + vertical(d_target[2], "target") + ".")
        if at_target and resting:
            s.append(f"The cube is on the target, resting on {support}.")
        elif at_target:
            s.append("The cube is over the target but not set down on it yet.")
        else:
            s.append("The cube is not on the target.")
    else:
        xy = {"X": d_cube[0], "Y": d_cube[1]}
        xyz = {"X": d_cube[0], "Y": d_cube[1], "Z": d_cube[2]}
        reach = reach_of_2(rec)
        if fingers == "opening" and rec["cube_rel_gripper"]["state"] == "in_gripper":
            reach = "between"
        if fingers == "opening" and not at_target:
            reach = None
        if reach == "between":
            s.append("The cube is between the fingers of the gripper" + (f", offset by {disp(xyz)}" if disp(xyz) else "") + ".")
        elif reach == "above":
            s.append(f"The gripper is directly above the cube, {abs(d_cube[2])} cm higher than it"
                     + (f", offset by {disp(xy)}" if disp(xy) else "") + ".")
        elif reach is not None:
            s.append(("The gripper is not directly above the cube: to be directly above it, it must move " + disp(xy) + "; " if disp(xy)
                      else "The gripper is over the cube; ") + vertical(d_cube[2], "cube") + ".")
        if at_target:
            s.append(f"The cube is on the target, resting on {support}." if resting else "The cube is on the target.")
        else:
            s.append(f"The cube rests on {support}, not on the target." if resting else "The cube is not on the target.")
    return " ".join(s)


def place_stack_height(rec: dict, other: dict, k: int) -> float:
    """Height (m) of the top of cube 1: the stack target of cube 2."""
    c1 = rec if k == 1 else other
    return c1["cube"]["position_xyz"][2] + CUBE_SIDE_M


def router_view_2(fingers: str, k: int, rec: dict, other: dict, place: dict) -> dict:
    g = rec["gripper"]
    d_cube = cm3(rec["cube_rel_gripper"]["delta_xyz"])
    d_target = cm3(rec["target_rel_gripper"]["delta_xyz"])
    gz, cz = cm(g["position_xyz"][2]), cm(rec["cube"]["position_xyz"][2])
    resting = place["resting_1"] if k == 1 else place["resting_2"]
    both = place["placed_1"] and place["placed_2"]
    phase = phase_of_2(fingers, rec, resting, both)
    situation = situation_text_2(fingers, k, rec, other, place, d_cube, d_target, gz, cz)
    return {
        "cube": k, "fingers": fingers, "phase": phase, "transitional": fingers in ("closing", "opening"),
        "closure": round(g["closure"], 3), "contact": round(g["contact_raw"], 3), "command": g["command"],
        "gripper_height_cm": gz, "cube_height_cm": cz,
        "cube_rel_gripper_cm": d_cube, "target_rel_gripper_cm": d_target,
        "target_rel_cube_cm": cm3(rec["target_rel_cube"]["delta_xyz"]), "at_target": rec["target_rel_cube"]["at_target"],
        "yaw_rel_sym_deg": round(math.degrees(rec["cube_rel_gripper"]["yaw_rel_sym"]), 1),
        "placement": place,
        "expected_move": expected_move(phase, d_cube, d_target, gz),
        "situation": situation,
        "state_text": f"Goal: {GOAL_TWO}\n\nCurrent situation: {situation}",
    }


def clearance(next_action: str, move: dict | None, fingers: str, rec: dict, other: dict) -> bool:
    """True when an empty, low gripper straddling a cube is asked a long horizontal move: it must lift first."""
    if move is None or move["axes"] == "Z" or fingers == "holding" or next_action not in MOVE_ACTIONS:
        return False
    if 100 * rec["gripper"]["position_xyz"][2] >= CLEAR_HEIGHT_CM:
        return False
    if max(move["steps_cm"].values()) < CLEAR_STEP_CM:
        return False
    return any(c["cube_rel_gripper"]["distance_xy"] <= STRADDLE_M for c in (rec, other))


# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------
def summarize(states: list[dict], e1: dict, e2: dict, expert1: list[dict], expert2: list[dict], stop: str) -> dict:
    last = states[-1]
    place = last["router"]["placement"]
    eff = np.array([s["gripper"]["position_xyz"] for s in states])
    seg1 = [s for s in states if s["router"]["cube"] == 1]
    eff1 = np.array([s["gripper"]["position_xyz"] for s in seg1]) if seg1 else eff[:1]
    decided = [s["router"] for s in states if s["router"].get("next_action")]
    right = [r["next_action"]["choice"] == r["phase"] for r in decided]
    moves = [r["movement_score"] for r in decided if r.get("movement_score")]
    per_phase = lambda rows: {a: sum(r["phase"] == a for r in rows) for a in ACTIONS}  # noqa: E731
    return {
        "stop_reason": stop,
        "task_finished": last["router"]["phase"] == FINISHED,
        "cube_1_placed": place["placed_1"], "cube_2_stacked": place["placed_2"],
        "final_cube_1_to_target_cm": place["cube1_to_target_cm"], "final_cube_2_to_stack_cm": place["cube2_to_stack_cm"],
        "steps": len(states) - 1, "steps_cube_1": len(seg1), "steps_cube_2": len(states) - 1 - len(seg1),
        "expert_steps_cube_1": len(e1["action"]) - 1, "expert_steps_cube_2_pick_and_place": len(e2["action"]) - 1,
        "gripper_path_cm": round(path_length_cm(eff), 1),
        "cube_1_segment_deviation_to_expert_42_cm": deviation_cm(eff1, e1["proprio_effector_pos"]),
        "steps_per_phase": {"run_cube_1": per_phase([s["router"] for s in seg1]), "run_cube_2": per_phase([s["router"] for s in states if s["router"]["cube"] == 2]),
                            "expert_42": per_phase(expert1), "expert_43": per_phase(expert2)},
        "clearance_lifts": sum(1 for s in states if s.get("action", {}).get("clearance")),
        "centred_descents": sum(1 for s in states if s.get("action", {}).get("centred_descent")),
        "next_action_agrees_with_rules": {"right": sum(right), "n": len(right)},
        "movement_agrees_with_rules": {"right": sum(m["all_right"] for m in moves), "n": len(moves)},
        "next_action_ms": {"mean": round(1000 * statistics.mean(r["next_action"]["seconds"] for r in decided), 0),
                           "median": round(1000 * statistics.median(r["next_action"]["seconds"] for r in decided), 0)} if decided else None,
        "step_ms_mean": round(1000 * statistics.mean(s["timing"]["step_seconds"] for s in states[:-1]), 0) if len(states) > 1 else None,
    }


# ---------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="openjev", choices=["openjev", "rules"])
    parser.add_argument("--episode", type=int, default=42, help="episode of the arm, cube 1 and the target")
    parser.add_argument("--cube2-episode", type=int, default=43, help="episode whose first cube position gives cube 2")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--max-steps", type=int, default=None, help="step cap (default: 3 x the two expert cycles)")
    parser.add_argument("--stall-steps", type=int, default=12)
    parser.add_argument("--finished-patience", type=int, default=3)
    parser.add_argument("--cm-per-unit", type=float, default=CM_PER_UNIT)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()

    def records_of(ep: int) -> list[dict]:
        path = STAGE8 / ("episode-42_steps.json" if ep == 42 else f"holdout/episode-{ep}_steps.json")
        return [r for r in json.loads(path.read_text())["records"] if r["in_scope"]]

    expert1, expert2 = records_of(args.episode), records_of(args.cube2_episode)
    e1 = load_episode(args.dataset, args.episode, 0, max(r["step"] for r in expert1), with_pixels=False)
    e2 = load_episode(args.dataset, args.cube2_episode, 0, max(r["step"] for r in expert2), with_pixels=False)
    max_steps = args.max_steps or 3 * (len(e1["action"]) + len(e2["action"]) - 2)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_episodes-{args.episode}-{args.cube2_episode}_{args.policy}"
    out_dir = args.out_dir / run_name
    img_dir = out_dir / "images"
    (img_dir if not args.no_images else out_dir).mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / f"{run_name}.log").open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Closed loop with two cubes, policy {args.policy}, arm / cube 1 / target from episode {args.episode}, cube 2 from episode "
        f"{args.cube2_episode}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"mapping as setup 1 ({args.cm_per_unit} cm per unit) plus the clearance rule: empty gripper below {CLEAR_HEIGHT_CM} cm, a cube within "
        f"{100 * STRADDLE_M:g} cm sideways, horizontal step of {CLEAR_STEP_CM} cm or more -> one 2 cm lift instead; centred descent: a lowering "
        f"move also closes the sideways offset, at most {CENTRE_GAIN_PER_STEP} per step; cube 2 reads on the target within {100 * STACK_AT_TARGET_XY_M:g} cm "
        f"sideways of the stack; stop at {max_steps} steps, "
        f"after {args.stall_steps} unchanged steps, or after {args.finished_patience} 'finished' answers")
    log(f"goal: {GOAL_TWO}")

    engine = None
    if args.policy == "openjev":
        import ask_openjev

        kwargs = {"model": args.model} if args.model else {}
        engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode=args.execution_mode, **kwargs)
        engine.model.branch_microbatch_size = args.microbatch
        log(f"engine loaded in {load_s:.1f} s, execution {engine.execution_mode}, microbatch {args.microbatch}")

    def predict(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        res = engine.predict(body)
        return res, time.perf_counter() - t0

    def decide(view: dict) -> dict:
        out = {"next_action": None, "movement_answers": None, "movement_seconds": 0.0, "move": None}
        if engine is None:
            out["next_action"] = {"choice": view["phase"], "p": 1.0, "probabilities": None, "seconds": 0.0, "tokens": 0}
            m = view["expected_move"]
            if view["phase"] in MOVE_ACTIONS and m is not None and m["axes"] is not None:
                out["move"] = {"axes": m["axes"], "signs": m["signs"], "steps_cm": m["steps_cm"]}
            return out
        res, dt = predict({"state": view["state_text"], "questions": {"q": Q_FLAT_TWO}})
        a = res["answers"]["q"]
        out["next_action"] = {"choice": a["choice"], "p": round(a["probabilities"][a["choice"]], 4),
                              "probabilities": {k: round(v, 4) for k, v in a["probabilities"].items()},
                              "seconds": dt, "tokens": res["usage"]["executed_input_tokens"]}
        if a["choice"] in MOVE_ACTIONS:
            body, _ = movement_request(a["choice"], view)
            if body is not None:
                res2, dt2 = predict(body)
                out["movement_seconds"] = dt2
                out["movement_answers"] = {k: {"choice": v["choice"], "probabilities": {kk: round(vv, 4) for kk, vv in v["probabilities"].items()}}
                                           for k, v in res2["answers"].items()}
                out["move"] = decode_movement(a["choice"], res2["answers"])
        return out

    env = make_env2()
    set_state2(env, e1, e2)
    frame = env.render()

    def observe() -> tuple[dict, dict, dict, dict, int, dict]:
        row, c1, c2 = perceive(env)
        place = placement(c1, c2)
        fingers = finger_state(c1["gripper"], c1["cube_rel_gripper"]["state"] == "in_gripper" or c2["cube_rel_gripper"]["state"] == "in_gripper")
        k = current_cube(fingers, c1, c2, place)
        rec, other = (c1, c2) if k == 1 else (c2, c1)
        if fingers == "holding":
            carry_offset(rec)
        return row, c1, c2, place, k, router_view_2(fingers, k, rec, other, place)

    if engine is not None:
        view0 = observe()[5]
        for _ in range(3):
            decide(view0)
        log("warm-up done")

    states: list[dict] = []
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    log("\n" + "=" * 110 + "\nper step: cube, fingers, rule label | answer p (ms) | move | OGBench action | realized move (cm), closure, contact\n" + "=" * 110)
    t = 0
    while True:
        row, c1, c2, place, k, view = observe()
        rec, other = (c1, c2) if k == 1 else (c2, c1)
        entry = {"step": t, "time": float(env._data.time), "success": bool(env._success), **rec,
                 "cubes": {"1": c1, "2": c2}, "current_cube": k, "router": view, "timing": {}}
        if not args.no_images:
            from PIL import Image

            path = img_dir / f"step_{t:04d}.png"
            Image.fromarray(frame).save(path)
            entry["image"] = path.relative_to(out_dir).as_posix()
            entry["image_uri"] = path.resolve().as_uri()
        if t == 0:
            log("  state:\n" + "\n".join("  | " + ln for ln in view["state_text"].splitlines()))
        if view["phase"] == FINISHED:
            stop = "finished"
        elif t >= max_steps:
            stop = "step_cap"
        elif view["situation"] == previous_text:
            stalled += 1
            if stalled >= args.stall_steps:
                stop = "stalled"
        else:
            stalled = 0
        previous_text = view["situation"]
        if stop is not None:
            states.append(entry)
            log(f"[step {t}] cube {k} {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break

        t0 = time.perf_counter()
        d = decide(view)
        choice = d["next_action"]["choice"]
        view["next_action"], view["movement_answers"], view["move"] = d["next_action"], d["movement_answers"], d["move"]
        view["movement_score"] = None
        if engine is not None and choice == view["phase"] and d["movement_answers"] is not None and view["expected_move"] is not None:
            view["movement_score"] = score_movement({kk: {"choice": v["choice"]} for kk, v in d["movement_answers"].items()}, view["expected_move"])
        lift_first = clearance(choice, d["move"], view["fingers"], rec, other)
        centred = None
        if lift_first:
            action = to_action("lift the cube", {"axes": "Z", "signs": {"Z": "+"}, "steps_cm": {"Z": 2}}, view["fingers"], args.cm_per_unit)
        else:
            action = to_action(choice, d["move"], view["fingers"], args.cm_per_unit)
            if view["fingers"] == "closing" and choice in MOVE_ACTIONS:
                action[4] = 1.0   # a close in progress goes on under a move answer; the empty-move value would open the fingers again
            if choice in ("lower the gripper onto the cube", "lower the cube onto the target") and d["move"] is not None:
                # centred descent: close the sideways offset to the object while going down (the expert's actions carry the same
                # small sideways components); the model decided the descent, the controller keeps it straight
                key = "cube_rel_gripper" if choice == "lower the gripper onto the cube" else "target_rel_gripper"
                dx, dy = rec[key]["delta_xyz"][:2]
                centred = [max(-CENTRE_GAIN_PER_STEP, min(CENTRE_GAIN_PER_STEP, 100 * v / args.cm_per_unit)) for v in (dx, dy)]
                action[0], action[1] = round(centred[0], 4), round(centred[1], 4)
        finished_answers = finished_answers + 1 if choice == FINISHED else 0
        entry["action"] = {"values": action, "meaning": ACTION_MEANING, "source": args.policy, "clearance": lift_first,
                           "centred_descent": centred is not None and any(abs(v) > 0 for v in centred)}
        before = np.asarray(row["proprio_effector_pos"], dtype=float)
        t1 = time.perf_counter()
        frame, _, _, _, _ = env.step(np.array(action))
        t_sim = time.perf_counter() - t1
        after_row = sim_row(env)
        after = np.asarray(after_row["proprio_effector_pos"], dtype=float)
        realized = {"effector_delta_cm": [round(100 * float(v), 2) for v in (after - before)],
                    "closure_after": round(float(np.asarray(after_row["proprio_gripper_opening"]).reshape(-1)[0]), 3),
                    "contact_after": round(float(np.asarray(after_row["proprio_gripper_contact"]).reshape(-1)[0]), 3)}
        entry["realized"] = realized
        entry["timing"] = {"next_action_seconds": d["next_action"]["seconds"], "movement_seconds": d["movement_seconds"],
                           "simulator_seconds": t_sim, "step_seconds": time.perf_counter() - t0}
        states.append(entry)

        ok = "OK   " if choice == view["phase"] else "WRONG"
        move_txt = "-" if d["move"] is None else d["move"]["axes"] + " " + " ".join(f"{ax}{d['move']['signs'][ax]}{d['move']['steps_cm'][ax]}" for ax in d["move"]["signs"])
        score = view["movement_score"]
        score_txt = "" if score is None else (" move OK" if score["all_right"] else " move WRONG")
        clear_txt = " [clearance lift]" if lift_first else (" [centred]" if centred and any(abs(v) > 0.005 for v in centred) else "")
        log(f"[step {t:>3}] cube {k} {view['fingers']:<12} {view['phase']:<32} | {ok} {choice!r} p={d['next_action']['p']:.2f} "
            f"({1000 * d['next_action']['seconds']:.0f}+{1000 * d['movement_seconds']:.0f} ms) | {move_txt:<14}{score_txt}{clear_txt} | a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
        if finished_answers >= args.finished_patience:
            stop = "router_finished"
            log(f"  stop ({stop}): {finished_answers} 'finished' answers in a row while the rules say {view['phase']!r}")
            break
        t += 1

    summary = summarize(states, e1, e2, expert1, expert2, stop)
    log("\n--- summary ---")
    for key, value in summary.items():
        log(f"  {key}: {value}")
    out = {
        "source": {"dataset": str(args.dataset), "episode_arm_cube1_target": args.episode, "episode_cube2": args.cube2_episode},
        "policy": args.policy, "generated": stamp, "goal": GOAL_TWO, "actions": ACTIONS, "descriptions": DESCRIPTIONS_TWO,
        "step_sizes_cm": STEP_SIZES, "high_cm": HIGH_CM,
        "mapping": {"cm_per_unit": args.cm_per_unit, "clearance": {"below_cm": CLEAR_HEIGHT_CM, "straddle_m": STRADDLE_M, "step_cm": CLEAR_STEP_CM},
                    "centred_descent_max_action": CENTRE_GAIN_PER_STEP, "action_meaning": ACTION_MEANING},
        "stack": {"cube_side_m": CUBE_SIDE_M, "tolerance_xy_m": STACK_TOL_XY_M, "tolerance_z_m": STACK_TOL_Z_M, "at_target_xy_m": STACK_AT_TARGET_XY_M},
        "stop_rules": {"max_steps": max_steps, "stall_steps": args.stall_steps, "finished_patience": args.finished_patience},
        "summary": summary, "blocks": [0, 1], "camera": CAMERA_FRONT_PIXELS, "conventions": CONVENTIONS,
        "expert_42": [{"step": i, "effector_xyz": e1["proprio_effector_pos"][i].tolist(), "cube_xyz": e1["privileged_block_0_pos"][i].tolist(),
                       "action": e1["action"][i].tolist(), "phase": expert1[i]["phase"]} for i in range(len(e1["action"]))],
        "states": states,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {out_dir / (run_name + '.json')}")
    log_file.close()


if __name__ == "__main__":
    main()
