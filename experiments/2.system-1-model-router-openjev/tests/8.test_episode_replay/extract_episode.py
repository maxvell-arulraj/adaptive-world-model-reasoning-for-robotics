#!/usr/bin/env python3
"""Extract the router material from every step of a perception JSON (output of episode_to_perception.py).

Stage 8 of the OpenJev experiment replays a real dataset episode instead of generated cases. This script
is the first step: it reads one perception JSON and writes, for every step, what the router needs and what
the comparison with the expert needs. No model is loaded; the standard library is enough.

For each step the record holds:

- the offsets in whole centimetres (the JSON is in metres); every component is kept, only 0 cm
  components are left out of the text;
- a finger state recomputed from the measured values (closure, closure velocity, command, held block),
  because the JSON's ``gripper.state`` flips to ``closing`` / ``opening`` on finger jitter;
- the pick-and-place cycle: the dataset's plan oracle chains several cycles on the same target, and only
  the first one is a clean reference (``--all-cycles`` keeps the others in scope);
- the state-based phase, i.e. the next action that the goal rules expect, from the JSON state words;
- the filled "current situation" text and the full ``state`` text (goal + situation) for ``ask()``;
- the expected move of that phase: axes, signs and step sizes toward the cube or the target;
- the recorded expert action: raw values, saturated signs, labels, and whether it agrees with the phase.

Outputs, written in this folder:

    episode-<id>_steps.json            one record per step, plus the goal and the rules used
    extract_episode_<timestamp>.log    per-step table, cycle boundaries, per-phase counts, agreement

    .venv/bin/python tests/8.test_episode_replay/extract_episode.py --json <perception.json>
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Thresholds (values of the JSON conventions where one exists) and the step ladder
# ---------------------------------------------------------------------------------------------
CLOSURE_OPEN = 0.12      # closure below this: the fingers are open (the jitter of an open gripper stays below it)
CLOSURE_SHUT = 0.35      # closure at or above this: the fingers are shut (JSON threshold closure_closed)
CLOSURE_VEL = 0.3        # |closure velocity| above this: the fingers are moving (JSON threshold closure_vel_moving)
COMMAND_CLOSE = 0.5      # gripper command (control / 255) at or above this: a close is being commanded
HIGH_CM = 10             # gripper height from which the JSON says "high" (gripper_height_low = 0.10 m)
SATURATED = 0.5          # |expert dx, dy, dz| at or above this counts as a deliberate move
GRIPPER_DEADBAND = 0.15  # |expert gripper value| below this is noise (the neutral noise reaches 0.13)
STEP_SIZES = [1, 2, 5, 10, 20]  # step ladder of the movement question, in cm (2 cm = one env step at full command, 1 cm = half)
ABOVE_XY_M = 0.02         # sideways band of "above the cube" (the JSON's rel_above_xy)
CLOSE_TOLERANCE_M = 0.01  # "between the fingers" needs the cube within this on every axis (test 9: the JSON's 2 cm distance let a
                          # close start 1.5 cm above the cube and push it away; the expert closes within 0.6 cm sideways)

# Phase labels are the option names of the next-action question.
ACTIONS = [
    "open the gripper",
    "move above the cube",
    "lower the gripper onto the cube",
    "close the gripper on the cube",
    "lift the cube",
    "move above the target",
    "lower the cube onto the target",
    "release the cube",
    "nothing, the task is finished",
]

# "tuned" is the wording kept after test_wording_flat.py; "first_draft" reproduces the logs of that test.
GOAL_TUNED = (
    "Pick up the cube with the gripper and place it on the target. The gripper points down and reaches the "
    "cube and the target from above. Rules for the next action, checked in this order. First, if the cube is "
    "on the target and the gripper is fully open and holds nothing, the task is finished. Second, if the gripper "
    "is closed and holds nothing, the only possible action is to open the gripper, whatever its position: a "
    "closed empty gripper can neither grasp nor carry. Then, while the gripper is open and holds nothing: if the "
    "cube is between its fingers, close the gripper on the cube; if the gripper is directly above the cube, lower "
    "the gripper onto the cube; otherwise move the gripper directly above the cube, keeping its height. Finally, "
    "while the gripper holds the cube: if the cube is on the target and rests on the table, release the cube; if "
    "the gripper is above the target, lower the cube onto the target; if the gripper is not high, lift the cube "
    "straight up; otherwise move the gripper above the target, keeping its height."
)
GOAL_FIRST_DRAFT = (
    "Pick up the cube with the gripper and place it on the target. The gripper points down and reaches the "
    "cube and the target from above. Rules for the next action, checked in this order. First, if the cube is "
    "on the target and the gripper holds nothing, the task is finished. Second, if the gripper is closed and "
    "holds nothing, the only possible action is to open the gripper, whatever its position: a closed empty "
    "gripper can neither grasp nor carry. Then, while the gripper is open and holds nothing: if the cube is "
    "between its fingers, close the gripper on the cube; if the gripper is above the cube, lower the gripper "
    "onto the cube; otherwise move the gripper above the cube, keeping its height. Finally, while the gripper "
    "holds the cube: if the cube is on the target and rests on the table, release the cube; if the gripper is "
    "above the target, lower the cube onto the target; if the gripper is not high, lift the cube straight up; "
    "otherwise move the gripper above the target, keeping its height."
)
GOALS = {"tuned": GOAL_TUNED, "first_draft": GOAL_FIRST_DRAFT}

FINGER_TEXT = {
    "open": "The gripper is fully open and holds nothing; its fingers are free to close.",
    "closing": "The gripper is closing its fingers on the cube; they are not clamped on it yet.",
    "holding": "The gripper is closed on the cube and holds it.",
    "opening": "The gripper is opening its fingers, not fully open yet, and no longer holds the cube.",
    "closed_empty": "The gripper is closed and holds nothing: its fingers are shut on nothing, so it cannot "
                    "grasp the cube until it opens.",
}
OPENING_EMPTY_TEXT = ("The gripper is opening its fingers and holds nothing; they are not fully open yet. The only possible "
                      "action is to go on opening the gripper: nothing can be grasped or moved until the fingers are fully "
                      "open.")   # test 9: with a cube-position sentence next to it, any opening wording drew a move or a close
FINGER_TEXT_FIRST_DRAFT = {
    **FINGER_TEXT,
    "open": "The gripper is open and holds nothing; its fingers are free to close.",
    "opening": "The gripper is opening its fingers and no longer holds the cube.",
}
HEIGHT_TEXT = {"at_table": "not high", "low": "not high", "high": "high"}
HEIGHT_TEXT_FIRST_DRAFT = {"at_table": "at table level", "low": "a low position", "high": "a high position"}
GRIPPER_IMPLIED = {"close the gripper on the cube": "+", "release the cube": "-"}


# ---------------------------------------------------------------------------------------------
# Units and text helpers
# ---------------------------------------------------------------------------------------------
def cm(value: float) -> int:
    """Metres to whole centimetres, halves rounded away from zero (0.015 -> 2, -0.015 -> -2)."""
    return int(math.copysign(math.floor(abs(value) * 100 + 0.5), value))


def cm3(vec) -> list[int]:
    return [cm(v) for v in vec]


def disp(parts: dict[str, int]) -> str:
    """{"X": -3, "Y": 16} -> "16 cm in the +Y direction and 3 cm in the -X direction" (largest first, 0 dropped)."""
    items = sorted(((a, v) for a, v in parts.items() if v != 0), key=lambda av: -abs(av[1]))
    texts = [f"{abs(v)} cm in the {'+' if v > 0 else '-'}{a} direction" for a, v in items]
    if not texts:
        return ""
    if len(texts) == 1:
        return texts[0]
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def vertical(dz: int, what: str) -> str:
    """'the cube is 26 cm below the gripper' / 'above the gripper' / 'level with the gripper'."""
    if dz < 0:
        return f"the {what} is {-dz} cm below the gripper"
    if dz > 0:
        return f"the {what} is {dz} cm above the gripper"
    return f"the {what} is level with the gripper"


def ranges(steps: list[int]) -> str:
    """[0, 1, 2, 5, 6] -> '0-2, 5-6'."""
    out, start, prev = [], None, None
    for s in steps:
        if start is None:
            start = prev = s
        elif s == prev + 1:
            prev = s
        else:
            out.append((start, prev))
            start = prev = s
    if start is not None:
        out.append((start, prev))
    return ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out) or "-"


# ---------------------------------------------------------------------------------------------
# State rules: fingers, phase, expected move
# ---------------------------------------------------------------------------------------------
def finger_state(g: dict, cube_between_fingers: bool) -> str:
    """open / closing / holding / opening / closed_empty from the measured finger values.

    The JSON label uses the closure velocity alone, so the jitter of an open gripper (closure up to 0.12)
    is labelled closing or opening, and a gripper that has just let go of the cube is 'released'. Here:
    a held block means holding; shut fingers (closure >= CLOSURE_SHUT) are closing while still moving
    inwards, opening while moving outwards, otherwise holding when the cube is between the fingers and
    closed_empty when it is not (the contact signal is not needed there: it flickers below its threshold
    for one step in the middle of a grasp, and it drops to 0 once the cube rests on the target while the
    fingers are still shut around it, which is still a hold that the release rule ends); half-closed
    fingers follow the velocity or a commanded close, only with the cube between the fingers (otherwise
    it is jitter, which reaches a closure of 0.21); a closure below CLOSURE_OPEN is open unless a close
    is being commanded.
    """
    if g["held_block"] is not None:
        return "holding"
    closure, vel, command = g["closure"], g["closure_velocity"], g["command"]
    if closure >= CLOSURE_SHUT:
        if vel > CLOSURE_VEL:
            return "closing"
        if vel < -CLOSURE_VEL:
            return "opening"
        return "holding" if cube_between_fingers else "closed_empty"
    if closure >= CLOSURE_OPEN:
        if not cube_between_fingers:    # finger jitter during an approach or after clearing the cube
            return "open"
        if vel > CLOSURE_VEL or command >= COMMAND_CLOSE:
            return "closing"
        if vel < -CLOSURE_VEL:
            return "opening"
        return "open"
    return "closing" if command >= COMMAND_CLOSE else "open"


def reach_of(rec: dict) -> str:
    """Where the cube is for an empty gripper, from the raw offsets: 'between' the fingers (within CLOSE_TOLERANCE_M on
    every axis), 'above' (sideways within the JSON's 2 cm band, cube more than the tolerance below: keep lowering),
    or 'away' (centre first). Replaces the JSON's in_gripper word (a 2 cm distance) for the close decision and the text."""
    dx, dy, dz = rec["cube_rel_gripper"]["delta_xyz"]
    if max(abs(dx), abs(dy), abs(dz)) <= CLOSE_TOLERANCE_M:
        return "between"
    if math.hypot(dx, dy) < ABOVE_XY_M and dz < -CLOSE_TOLERANCE_M:
        return "above"
    return "away"


def phase_of(fingers: str, rec: dict) -> str:
    """The next action the goal rules expect, from the JSON state words (same order as in GOAL)."""
    at_target = rec["target_rel_cube"]["at_target"]
    on_table = rec["cube"]["state"] == "on_table"
    reach = reach_of(rec)
    trg = rec["target_rel_gripper"]["state"]
    high = rec["gripper"]["height_state"] == "high"
    if fingers == "holding":
        if at_target and on_table:
            return "release the cube"
        if trg == "above_target":
            return "lower the cube onto the target"
        if not high:
            return "lift the cube"
        return "move above the target"
    if fingers == "opening":            # transitional: at the target the release goes on until the fingers are open;
        return "release the cube" if at_target else "open the gripper"   # elsewhere they open after a close that caught nothing
    if fingers == "closed_empty":
        return "open the gripper"
    if fingers == "closing":            # transitional: the close goes on until the cube is held
        return "close the gripper on the cube"
    if at_target:
        return "nothing, the task is finished"
    if reach == "between":
        return "close the gripper on the cube"
    if reach == "above":
        return "lower the gripper onto the cube"
    return "move above the cube"


def step_for(remaining: int) -> int:
    """Largest step of the ladder that does not go past the remaining distance (the smallest step below it)."""
    fits = [s for s in STEP_SIZES if s <= remaining]
    return max(fits) if fits else STEP_SIZES[0]


def xy_move(obj: str, d: list[int]) -> dict:
    comps = {a: v for a, v in zip("XY", d[:2]) if v != 0}
    return {
        "object": obj,
        "axes": "".join(comps) or None,
        "signs": {a: "+" if v > 0 else "-" for a, v in comps.items()},
        "remaining_cm": {a: abs(v) for a, v in comps.items()},
        "steps_cm": {a: step_for(abs(v)) for a, v in comps.items()},
    }


def z_move(obj: str | None, dz: int) -> dict:
    sign = "+" if dz > 0 else "-"
    return {"object": obj, "axes": "Z", "signs": {"Z": sign}, "remaining_cm": {"Z": abs(dz)},
            "steps_cm": {"Z": step_for(abs(dz))}}


def expected_move(phase: str, d_cube: list[int], d_target: list[int], gz: int) -> dict | None:
    """Axes, signs and step sizes the movement questions should answer for this phase; None when no move."""
    if phase == "move above the cube":
        return xy_move("cube", d_cube)
    if phase == "move above the target":
        return xy_move("target", d_target)
    if phase == "lower the gripper onto the cube":
        return z_move("cube", d_cube[2])
    if phase == "lower the cube onto the target":
        return z_move("target", d_target[2])
    if phase == "lift the cube":
        return z_move(None, max(HIGH_CM - gz, 1))   # distance to the "high" band
    return None


# ---------------------------------------------------------------------------------------------
# Situation text (placeholders filled from the record)
# ---------------------------------------------------------------------------------------------
def situation_text(rec: dict, fingers: str, d_cube: list[int], d_target: list[int], gz: int, cz: int, wording: str = "tuned") -> str:
    tuned = wording == "tuned"
    at_target = rec["target_rel_cube"]["at_target"]
    on_table = rec["cube"]["state"] == "on_table"
    height_text = HEIGHT_TEXT if tuned else HEIGHT_TEXT_FIRST_DRAFT
    finger_text = (FINGER_TEXT if tuned else FINGER_TEXT_FIRST_DRAFT)[fingers]
    if fingers == "opening" and not at_target:   # fingers opening after a close that caught nothing, not a release
        finger_text = OPENING_EMPTY_TEXT
    s = [finger_text, f"The gripper is {gz} cm above the table, {height_text[rec['gripper']['height_state']]}."]
    too_low = (tuned and fingers == "holding" and rec["gripper"]["height_state"] != "high"
               and rec["target_rel_gripper"]["state"] != "above_target")
    if too_low:
        s.append("It is too low to carry the cube: it must be lifted first.")
    if fingers == "holding":
        s.append("The cube is still resting on the table." if on_table
                 else f"The cube is lifted, its base {max(cz - 2, 0)} cm above the table.")
        xy = {"X": d_target[0], "Y": d_target[1]}
        if rec["target_rel_gripper"]["state"] == "above_target":
            s.append(f"The gripper is above the target, {abs(d_target[2])} cm higher than it"
                     + (f", offset by {disp(xy)}" if disp(xy) else "") + ".")
        elif not too_low:   # a target path next to a low gripper draws the answer away from the lift
            s.append((f"To be above the target, the gripper must move {disp(xy)}; " if disp(xy)
                      else "The gripper is over the target; ") + vertical(d_target[2], "target") + ".")
        if at_target and on_table:
            s.append("The cube is on the target, resting on the table.")
        elif at_target:
            s.append("The cube is over the target but not set down on it yet.")
        else:
            s.append("The cube is not on the target.")
    else:
        xy = {"X": d_cube[0], "Y": d_cube[1]}
        xyz = {"X": d_cube[0], "Y": d_cube[1], "Z": d_cube[2]}
        reach = reach_of(rec)
        if fingers == "opening" and rec["cube_rel_gripper"]["state"] == "in_gripper":
            reach = "between"   # no close is pending while the fingers open: the JSON's 2 cm reading, as before step 6
        if fingers == "opening" and not at_target:
            reach = None        # fingers opening after a close that caught nothing: no cube-position sentence (test 9)
        if reach == "between":
            s.append("The cube is between the fingers of the gripper"
                     + (f", offset by {disp(xyz)}" if disp(xyz) else "") + ".")
        elif reach == "above":
            s.append(f"The gripper is {'directly ' if tuned else ''}above the cube, {abs(d_cube[2])} cm higher than it"
                     + (f", offset by {disp(xy)}" if disp(xy) else "") + ".")
        elif reach is not None:
            to_be = "The gripper is not directly above the cube: to be directly above it, it must move" if tuned else "To be above the cube, the gripper must move"
            s.append((f"{to_be} {disp(xy)}; " if disp(xy)
                      else "The gripper is over the cube; ") + vertical(d_cube[2], "cube") + ".")
        if at_target:
            s.append("The cube is on the target.")
        else:
            s.append("The cube rests on the table, not on the target." if on_table else "The cube is not on the target.")
    return " ".join(s)


# ---------------------------------------------------------------------------------------------
# Expert action and agreement with the phase
# ---------------------------------------------------------------------------------------------
def _sign(v: float, threshold: float) -> str:
    return "+" if v >= threshold else "-" if v <= -threshold else "0"


def expert_summary(rec: dict) -> dict:
    ea = rec["expert_action"]
    vals = ea.get("values")
    if vals is None or any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return {"values": None, "move": ea.get("move"), "gripper": ea.get("gripper"),
                "xyz_sign": None, "gripper_sign": None}
    return {
        "values": [round(v, 3) for v in vals],
        "move": ea["move"],
        "gripper": ea["gripper"],
        "xyz_sign": {a: _sign(v, SATURATED) for a, v in zip("XYZ", vals[:3])},
        "gripper_sign": _sign(vals[4], GRIPPER_DEADBAND),
    }


def implied_signs(move: dict | None) -> dict[str, str | None]:
    """Per axis: '+', '-', '0' (no motion expected) or None (the phase does not constrain that axis).

    An XY move leaves Z free (the expert changes height on the way); a Z move leaves X and Y free (small
    corrections); a gripper action or the finished state expects no motion at all.
    """
    if move is None:
        return {"X": "0", "Y": "0", "Z": "0"}
    if move["axes"] == "Z":
        return {"X": None, "Y": None, "Z": move["signs"]["Z"]}
    return {"X": move["signs"].get("X", "0"), "Y": move["signs"].get("Y", "0"), "Z": None}


def agreement(move: dict | None, expert: dict) -> tuple[bool | None, bool]:
    """(agrees, evidence): agrees is False when a saturated expert component contradicts the phase on a
    constrained axis; evidence is True when at least one saturated component falls on a constrained axis."""
    if expert["xyz_sign"] is None:
        return None, False
    implied = implied_signs(move)
    agrees, evidence = True, False
    for a in "XYZ":
        e = expert["xyz_sign"][a]
        if implied[a] is None or e == "0":
            continue
        evidence = True
        if e != implied[a]:
            agrees = False
    return agrees, evidence


# ---------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", required=True, type=Path, help="perception JSON of one episode")
    parser.add_argument("--out", type=Path, default=None, help="output records (default: episode-<id>_steps.json here)")
    parser.add_argument("--wording", default="tuned", choices=list(GOALS), help="goal and situation text (default: tuned)")
    parser.add_argument("--out-dir", type=Path, default=None, help="folder for the records and the log (default: this folder)")
    parser.add_argument("--all-cycles", action="store_true", help="keep every cycle in scope (default: cycle 1 only)")
    args = parser.parse_args()

    data = json.loads(args.json.read_text())
    states = data["states"]
    episode = data.get("episode")
    folder = args.out_dir or Path(__file__).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = folder / f"extract_episode_{episode}_{stamp}.log"
    out_path = args.out or folder / f"episode-{episode}_steps.json"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Stage 8 extraction, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"source: {args.json}")
    log(f"episode {episode}, {len(states)} steps, JSON units: {data['conventions']['units']!r}; "
        f"values below are in whole cm")
    log(f"finger thresholds: open < {CLOSURE_OPEN}, shut >= {CLOSURE_SHUT}, moving |vel| > {CLOSURE_VEL}, "
        f"close commanded >= {COMMAND_CLOSE}; high from {HIGH_CM} cm; expert saturated |a| >= {SATURATED}, "
        f"gripper deadband {GRIPPER_DEADBAND}; step ladder {STEP_SIZES} cm; close tolerance {100 * CLOSE_TOLERANCE_M:g} cm per axis")

    records = []
    cycle, releasing, held = 1, False, False
    for rec in states:
        g = rec["gripper"]
        fingers = finger_state(g, rec["cube_rel_gripper"]["state"] == "in_gripper")
        at_target = rec["target_rel_cube"]["at_target"]
        # a cycle completes when the fingers are open again after the cube, held during the cycle, was released
        if fingers == "holding":
            held, releasing = True, False
        elif held and (fingers == "opening" or (fingers == "closed_empty" and at_target)):
            releasing = True
        elif fingers == "open" and releasing:
            cycle += 1
            releasing = held = False

        d_cube = cm3(rec["cube_rel_gripper"]["delta_xyz"])
        d_target = cm3(rec["target_rel_gripper"]["delta_xyz"])
        d_ct = cm3(rec["target_rel_cube"]["delta_xyz"])
        gz, cz = cm(g["position_xyz"][2]), cm(rec["cube"]["position_xyz"][2])
        phase = phase_of(fingers, rec)
        move = expected_move(phase, d_cube, d_target, gz)
        expert = expert_summary(rec)
        agrees, evidence = agreement(move, expert)
        g_implied = GRIPPER_IMPLIED.get(phase)
        g_agrees = None if g_implied is None or expert["gripper_sign"] is None else expert["gripper_sign"] == g_implied
        situation = situation_text(rec, fingers, d_cube, d_target, gz, cz, args.wording)
        records.append({
            "step": rec["step"], "time": rec["time"], "success": rec["success"],
            "cycle": cycle, "in_scope": args.all_cycles or cycle == 1,
            "fingers": fingers, "fingers_json": g["state"],
            "closure": round(g["closure"], 3), "closure_velocity": round(g["closure_velocity"], 3),
            "command": round(g["command"], 3), "contact": round(g["contact_raw"], 3), "held_block": g["held_block"],
            "gripper_height_cm": gz, "height_state": g["height_state"],
            "cube_height_cm": cz, "cube_state": rec["cube"]["state"],
            "cube_rel_gripper_cm": d_cube, "cube_rel_gripper_state": rec["cube_rel_gripper"]["state"],
            "target_rel_gripper_cm": d_target, "target_rel_gripper_state": rec["target_rel_gripper"]["state"],
            "target_rel_cube_cm": d_ct, "target_rel_cube_state": rec["target_rel_cube"]["state"], "at_target": at_target,
            "yaw_rel_sym_deg": round(math.degrees(rec["cube_rel_gripper"]["yaw_rel_sym"]), 1),
            "phase": phase, "transitional": fingers in ("closing", "opening"),
            "expected_move": move,
            "situation": situation,
            "state_text": f"Goal: {GOALS[args.wording]}\n\nCurrent situation: {situation}",
            "expert": expert, "expert_agrees": agrees, "expert_evidence": evidence, "expert_gripper_agrees": g_agrees,
        })

    # ---- per-step table -----------------------------------------------------------------------
    log("\n" + "=" * 120)
    log("per-step table: step, cycle (* = in scope), fingers (JSON label when different), gripper height, "
        "cube and target offsets from the gripper in cm, phase, expected move, expert signs XYZ+gripper, agreement")
    log("=" * 120)
    for r in records:
        f_txt = r["fingers"] + (f"({r['fingers_json']})" if r["fingers_json"] != r["fingers"] else "")
        m = r["expected_move"]
        m_txt = "-" if m is None else (f"{m['axes']} " + " ".join(f"{a}{m['signs'][a]}{m['steps_cm'][a]}/{m['remaining_cm'][a]}" for a in m["signs"]))
        e = r["expert"]
        e_txt = "none" if e["xyz_sign"] is None else "".join(e["xyz_sign"][a] for a in "XYZ") + e["gripper_sign"]
        a_txt = "-" if r["expert_agrees"] is None else ("ok" if r["expert_agrees"] else "DIFF") + ("" if r["expert_evidence"] else "(no evidence)")
        g_txt = "" if r["expert_gripper_agrees"] is None else (" grip ok" if r["expert_gripper_agrees"] else " grip DIFF")
        log(f"{r['step']:>3} c{r['cycle']}{'*' if r['in_scope'] else ' '} {f_txt:<22} h={r['gripper_height_cm']:>2}{r['height_state'][0]} "
            f"cube={str(r['cube_rel_gripper_cm']):<16}{r['cube_rel_gripper_state']:<11} targ={str(r['target_rel_gripper_cm']):<16}"
            f"{r['target_rel_gripper_state']:<13} {r['phase']:<32} {m_txt:<22} expert={e_txt:<5} {a_txt}{g_txt}")

    # ---- summary ------------------------------------------------------------------------------
    log("\n--- summary ---")
    by_cycle = defaultdict(list)
    for r in records:
        by_cycle[r["cycle"]].append(r["step"])
    log("cycles (a cycle completes when the fingers are open again after a release on the target): "
        + "; ".join(f"cycle {c}: steps {ranges(s)}" for c, s in sorted(by_cycle.items())))
    relabelled = [r for r in records if r["fingers_json"] != r["fingers"]]
    log(f"finger state recomputed: {len(relabelled)} of {len(records)} steps differ from the JSON label: "
        + ", ".join(f"{r['step']} {r['fingers_json']}->{r['fingers']}" for r in relabelled))

    scope = [r for r in records if r["in_scope"]]
    log(f"\nin scope: {len(scope)} steps ({ranges([r['step'] for r in scope])}); {sum(r['transitional'] for r in scope)} transitional")
    log(f"{'phase':<32} {'n':>3}  steps                 agreement with the expert (steps with evidence)   gripper channel")
    for phase in ACTIONS:
        rows = [r for r in scope if r["phase"] == phase]
        if not rows:
            log(f"{phase:<32} {0:>3}  -")
            continue
        ev = [r for r in rows if r["expert_evidence"]]
        ok = [r for r in ev if r["expert_agrees"]]
        agree_txt = f"{len(ok)}/{len(ev)} ok" if ev else "no saturated expert move on a constrained axis"
        diff = [r["step"] for r in ev if not r["expert_agrees"]]
        if diff:
            agree_txt += f", DIFF at {ranges(diff)}"
        g_rows = [r for r in rows if r["expert_gripper_agrees"] is not None]
        g_txt = f"{sum(r['expert_gripper_agrees'] for r in g_rows)}/{len(g_rows)} ok" if g_rows else "-"
        log(f"{phase:<32} {len(rows):>3}  {ranges([r['step'] for r in rows]):<21} {agree_txt:<50} {g_txt}")

    log("\nexpert XYZ labels (JSON) per phase in scope, for reference:")
    for phase in ACTIONS:
        rows = [r for r in scope if r["phase"] == phase]
        if rows:
            counts = defaultdict(int)
            for r in rows:
                counts[f"{r['expert']['move']}/{r['expert']['gripper']}"] += 1
            log(f"  {phase:<32} " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))

    log("\nfirst in-scope situation text of each phase:")
    seen = set()
    for r in scope:
        if r["phase"] in seen:
            continue
        seen.add(r["phase"])
        log(f"  [step {r['step']}, {r['phase']}]\n    {r['situation']}")

    out = {
        "source": str(args.json), "episode": episode, "generated": stamp,
        "wording": args.wording, "goal": GOALS[args.wording], "actions": ACTIONS, "step_sizes_cm": STEP_SIZES,
        "thresholds": {"closure_open": CLOSURE_OPEN, "closure_shut": CLOSURE_SHUT, "closure_vel": CLOSURE_VEL,
                       "command_close": COMMAND_CLOSE, "high_cm": HIGH_CM, "expert_saturated": SATURATED,
                       "expert_gripper_deadband": GRIPPER_DEADBAND, "close_tolerance_cm": 100 * CLOSE_TOLERANCE_M},
        "records": records,
    }
    out_path.write_text(json.dumps(out, indent=1))
    log(f"\nwrote {len(records)} records to {out_path}")
    log(f"log: {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
