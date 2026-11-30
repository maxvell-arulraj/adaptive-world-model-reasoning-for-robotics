#!/usr/bin/env python3
"""Rewording of test 3 to get the best out of SemIf, without touching its cases.

Test 3 asks each type of question ("family") with one wording. This script asks the same cases, with the same ground truth
(imported from test_simple_use_case.py), under several wordings, and keeps the best one per family:

- a question wording : the same text for every case of the family, with nothing specific to a case
- a set of options   : the same options for every case of the family, the descriptions saying when each one applies
- a state style      : how the same situation is written; objects and axes always stay in the same order, gripper, cube, target
                       and x, y, z, so distances are never sorted

Two kinds of state style are told apart, since they are not the same change:

- same facts      : another way to write what the state of test 3 says
- computed facts  : the state also gives distances or offsets computed by the code

A wording chosen on the cases it is checked on looks better than it is, so the winners are checked on a hold-out set: other
positions, heights and thresholds, seen by no wording during the selection.

    .venv/bin/python tests/4.test_simple_use_case_wording_tuning/test_wording_tuning.py [--families closer next_action]
"""

from __future__ import annotations

import argparse
import datetime
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

# test_simple_use_case.py holds the cases and the ground truth; it also makes ask_semif.py importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3.test_simple_use_case"))
import test_simple_use_case as base

ask_semif = base.ask_semif

# --------------------------------------------------------------------------------------------
# Hold-out sets: same kinds of cases as test 3, other values
# --------------------------------------------------------------------------------------------
HOLDOUT_HEIGHTS_CM = [3, 6, 9, 13, 17, 25, 35, 60]
HOLDOUT_THRESHOLDS_CM = [15, 25]
HOLDOUT_RAIL_GRIPPER = [5, 20, 35, 45, 60, 75, 90]
HOLDOUT_RAIL_CUBE = [20, 60, 90]
HOLDOUT_RAIL_TARGET = [35, 75]
Z = base.TABLE_Z
T4 = (0.520, 0.060, Z)
C4 = (0.350, -0.120, Z)
HOLDOUT_CASES_3D = [  # the phases of base.CASES_3D, with other coordinates
    ((0.480, 0.020, 0.260), C4, T4, False),
    ((0.250, 0.040, 0.210), C4, T4, False),
    ((0.350, -0.120, 0.190), C4, T4, False),
    ((0.350, -0.120, 0.070), C4, T4, False),
    ((0.350, -0.120, 0.026), C4, T4, False),
    ((0.350, -0.120, 0.035), (0.350, -0.120, 0.035), T4, True),
    ((0.350, -0.120, 0.160), (0.350, -0.120, 0.160), T4, True),
    ((0.520, -0.050, 0.170), (0.520, -0.050, 0.170), T4, True),
    ((0.520, 0.060, 0.140), (0.520, 0.060, 0.140), T4, True),
    ((0.520, 0.060, 0.065), (0.520, 0.060, 0.065), T4, True),
    ((0.520, 0.060, 0.028), (0.520, 0.060, 0.028), T4, True),
    ((0.440, 0.060, 0.220), (0.560, 0.060, Z), T4, False),
    ((0.420, 0.150, 0.180), (0.300, 0.040, Z), T4, False),
    ((0.520, 0.060, 0.240), (0.520, 0.060, Z), T4, False),
]

# --------------------------------------------------------------------------------------------
# State styles. A state style maps the arguments of a case to the text of the state.
# --------------------------------------------------------------------------------------------
def rail_compact(g, c, t, holding):
    grip = "holds the cube" if holding else "is open and holds nothing"
    return f"Positions on a straight rail, in cm from its left end: gripper {g}, cube {c}, target {t}. The gripper {grip}."


def side(offset):
    if offset == 0:
        return "at the same position"
    return f"{abs(offset)} cm to the {'right' if offset > 0 else 'left'}"


RAIL_STYLES = {
    "text": lambda g, c, t, holding: base.rail_state(g, c, t, holding, "text"),
    "json": lambda g, c, t, holding: base.rail_state(g, c, t, holding, "json"),
    "compact": rail_compact,
    "distances": lambda g, c, t, holding: f"{rail_compact(g, c, t, holding)} Distance from the gripper: cube {abs(c - g)} cm, target {abs(t - g)} cm.",
    "offsets": lambda g, c, t, holding: f"{rail_compact(g, c, t, holding)} Seen from the gripper, the cube is {side(c - g)} and the target is {side(t - g)}.",
}


def state_3d_offsets(g, c, t, holding):
    cm = [round(100 * (c[i] - g[i]), 1) for i in range(3)]
    tm = [round(100 * (t[i] - g[i]), 1) for i in range(3)]
    return (f"{base.state_3d(g, c, t, holding, 'text')} Seen from the gripper, in cm: cube dx={cm[0]}, dy={cm[1]}, dz={cm[2]}; "
            f"target dx={tm[0]}, dy={tm[1]}, dz={tm[2]}.")


STYLES_3D = {
    "text": lambda g, c, t, holding: base.state_3d(g, c, t, holding, "text"),
    "json": lambda g, c, t, holding: base.state_3d(g, c, t, holding, "json"),
    "offsets": state_3d_offsets,
}
DISTANCE_STYLES = {
    "as_is": lambda key, h: base.STATES_1D[key].format(h=h, m=h / 100),
    "m_2_decimals": lambda key, h: (f"The gripper is {h / 100:.2f} m above the cube." if key == "meters" else base.STATES_1D[key].format(h=h, m=h / 100)),
}
COMPUTED_FACTS = {"distances", "offsets"}

# --------------------------------------------------------------------------------------------
# Cases of a family: a list of (arguments of the state style, threshold or None, expected answer)
# --------------------------------------------------------------------------------------------
def rail_items(key, grid):
    saved = base.RAIL_GRIPPER, base.RAIL_CUBE, base.RAIL_TARGET
    if grid == "holdout":
        base.RAIL_GRIPPER, base.RAIL_CUBE, base.RAIL_TARGET = HOLDOUT_RAIL_GRIPPER, HOLDOUT_RAIL_CUBE, HOLDOUT_RAIL_TARGET
    items = []
    for g, c, t, holding, qs in base.rail_cases():
        for q_key, _, _, _, expected in qs:
            tie = key in ("closer", "cube_closer_noul") and abs(c - g) == abs(t - g)
            if q_key == key and not tie:
                items.append(((g, c, t, holding), None, expected))
    base.RAIL_GRIPPER, base.RAIL_CUBE, base.RAIL_TARGET = saved
    return items


def items_3d(key, grid):
    cases = HOLDOUT_CASES_3D if grid == "holdout" else base.CASES_3D
    items = []
    for g, c, t, holding in cases:
        for q_key, _, _, _, expected in base.questions_3d(g, c, t, holding):
            if q_key == key:
                items.append(((g, c, t, holding), None, expected))
    return items


def distance_items(rule, grid):
    """``rule`` maps (height, threshold) to the expected answer."""
    heights = HOLDOUT_HEIGHTS_CM if grid == "holdout" else base.HEIGHTS_CM
    thresholds = HOLDOUT_THRESHOLDS_CM if grid == "holdout" else base.THRESHOLDS_CM
    return [((key, h), t, rule(h, t)) for t in thresholds for key in base.STATES_1D for h in heights]


def bin_items(grid):
    heights = HOLDOUT_HEIGHTS_CM if grid == "holdout" else base.HEIGHTS_CM
    return [((key, h), None, base.SCORE_BINS[base.score_bin(h)][2]) for key in base.STATES_1D for h in heights]


# --------------------------------------------------------------------------------------------
# Wordings. A wording is (question, options, question type); "{t}" stands for the threshold of the case.
# --------------------------------------------------------------------------------------------
TRUTH = {"yes": "the numbers and facts given make this true", "no": "the numbers and facts given make this false"}


def noul_wordings(question, reworded):
    return {"base": (question, None, "noul"), "base+truth": (question, TRUTH, "choice"),
            "reworded": (reworded, None, "noul"), "reworded+truth": (reworded, TRUTH, "choice")}


TASK = "The task is to pick the cube and place it on the target."
ACTION_NAMES = {"move toward the cube": None, "grasp the cube": None, "move toward the target": None, "release the cube": None}
ACTION_CONDITIONS = {"move toward the cube": "when the gripper holds nothing and is not at the cube",
                     "grasp the cube": "when the gripper holds nothing and is at the cube",
                     "move toward the target": "when the gripper holds the cube and is not at the target",
                     "release the cube": "when the gripper holds the cube and is at the target"}
CLOSER_OPTIONS = {"the cube": "the distance from the gripper to the cube is the smaller one",
                  "the target": "the distance from the gripper to the target is the smaller one"}
DIRECTION_BASE = {"left": "toward smaller positions", "right": "toward larger positions", "stay": "the gripper is already at the cube"}
DIRECTION_OPTIONS = {"left": "the cube is at a smaller position than the gripper", "right": "the cube is at a larger position than the gripper",
                     "stay": "the cube and the gripper are at the same position"}
DIRECTIONS_DESCRIBED = {"+x": "the cube is mostly toward larger x", "+x+y": "the cube is toward larger x and larger y",
                        "+y": "the cube is mostly toward larger y", "-x+y": "the cube is toward smaller x and larger y",
                        "-x": "the cube is mostly toward smaller x", "-x-y": "the cube is toward smaller x and smaller y",
                        "-y": "the cube is mostly toward smaller y", "+x-y": "the cube is toward larger x and smaller y",
                        "centered": "the cube is within 1 cm of the gripper horizontally"}
DIRECTIONS_PLAIN = {d: None for d in base.DIRECTIONS_XY}
MOVE_BASE = {"move_xy": "move horizontally", "move_down": "move down", "move_up": "move up", "hold_position": "do not move"}
MOVE_CONDITIONS = {"move_xy": "move horizontally, when the gripper is not above the object it must reach next",
                   "move_down": "move down, when the gripper is above that object and higher than it",
                   "move_up": "move up, when the gripper holds the cube too low to travel",
                   "hold_position": "do not move, when the gripper is at that object or the task is finished"}
GRIP_BASE = {"close": "close to grasp", "open": "open to release", "neutral": "keep as they are"}
GRIP_CONDITIONS = {"close": "close to grasp, only when the gripper is empty and at the cube",
                   "open": "open to release, only when the gripper holds the cube and the cube is on the target",
                   "neutral": "keep as they are, in every other situation"}
MOVE_Q = f"{TASK} What is the next move of the gripper?"
GRIP_Q = "What should the gripper fingers do now?"
CUBE_DIRECTION_Q = "Seen from the gripper, in which horizontal direction (world axes) is the cube?"


def family(section, items, styles, wordings):
    return {"section": section, "items": items, "styles": styles, "wordings": wordings}


FAMILIES = {
    # Section 1: only the yes/no questions are tuned, the two others are already above 94 %
    "within": family("1", lambda g: distance_items(lambda h, t: "yes" if h < t else "no", g), DISTANCE_STYLES, noul_wordings(
        "Is the cube within {t} cm of the gripper?", "Is the distance between the gripper and the cube at most {t} cm?")),
    "less_than": family("1", lambda g: distance_items(lambda h, t: "yes" if h < t else "no", g), DISTANCE_STYLES, noul_wordings(
        "Is the gripper less than {t} cm away from the cube?", "Is the distance from the gripper to the cube below {t} cm?")),
    "reachable": family("1", lambda g: distance_items(lambda h, t: "yes" if h < t else "no", g), DISTANCE_STYLES, noul_wordings(
        "The gripper can grasp the cube only if it is closer than {t} cm. Can it grasp the cube now?",
        "Grasping needs a distance under {t} cm. Is the distance from the gripper to the cube under {t} cm?")),
    "farther": family("1", lambda g: distance_items(lambda h, t: "yes" if h > t else "no", g), DISTANCE_STYLES, noul_wordings(
        "Is the gripper more than {t} cm away from the cube?", "Is the distance from the gripper to the cube above {t} cm?")),
    "near_far": family("1", lambda g: distance_items(lambda h, t: "near" if h < t else "far", g), DISTANCE_STYLES, {
        "base": ("How far is the cube from the gripper?", {"near": "closer than {t} cm", "far": "farther than {t} cm"}, "choice")}),
    "score_bins": family("1", bin_items, DISTANCE_STYLES, {
        "base": ("How far is the gripper from the cube?", {label: None for _, _, label in base.SCORE_BINS}, "score")}),
    # Section 2
    "direction": family("2", lambda g: rail_items("direction", g), RAIL_STYLES, {
        "base": ("In which direction should the gripper move to reach the cube?", DIRECTION_BASE, "choice"),
        "conditions": ("In which direction should the gripper move to reach the cube?", DIRECTION_OPTIONS, "choice"),
        "compare": ("Compare the position of the gripper with the position of the cube. In which direction should the gripper move to reach the cube?", DIRECTION_OPTIONS, "choice")}),
    "closer": family("2", lambda g: rail_items("closer", g), RAIL_STYLES, {
        "base": ("Which object is closer to the gripper?", {"the cube": None, "the target": None}, "choice"),
        "conditions": ("Which object is closer to the gripper?", CLOSER_OPTIONS, "choice"),
        "compare": ("Compare the distance from the gripper to the cube with the distance from the gripper to the target. Which object is closer to the gripper?", CLOSER_OPTIONS, "choice")}),
    "cube_closer_noul": family("2", lambda g: rail_items("cube_closer_noul", g), RAIL_STYLES, noul_wordings(
        "Is the cube closer to the gripper than the target is?", "Is the distance from the gripper to the cube smaller than the distance from the gripper to the target?")),
    "next_action": family("2", lambda g: rail_items("next_action", g), RAIL_STYLES, {
        "base": (f"{TASK} What should the robot do next?", ACTION_NAMES, "choice"),
        "conditions": (f"{TASK} What should the robot do next?", ACTION_CONDITIONS, "choice"),
        "match": (f"{TASK} Choose the action whose condition holds in this situation.", ACTION_CONDITIONS, "choice")}),
    # Section 3
    "direction_xy": family("3", lambda g: items_3d("direction_xy", g), STYLES_3D, {
        "base": (CUBE_DIRECTION_Q, DIRECTIONS_PLAIN, "choice"),
        "described": (CUBE_DIRECTION_Q, DIRECTIONS_DESCRIBED, "choice"),
        "compare": ("Compare the x and y coordinates of the gripper and the cube. In which horizontal direction (world axes) is the cube, seen from the gripper?", DIRECTIONS_DESCRIBED, "choice")}),
    "above": family("3", lambda g: items_3d("above", g), STYLES_3D, noul_wordings(
        "Is the gripper directly above the cube (within 1 cm horizontally)?", "Is the horizontal distance between the gripper and the cube under 1 cm?")),
    "at_target": family("3", lambda g: items_3d("at_target", g), STYLES_3D, noul_wordings(
        "Is the cube placed on the target?", "Is the cube within 1 cm of the target horizontally and resting on the table?")),
    "move": family("3", lambda g: items_3d("move", g), STYLES_3D, {
        "base": (MOVE_Q, MOVE_BASE, "choice"),
        "conditions": (MOVE_Q, MOVE_CONDITIONS, "choice"),
        "match": (f"{TASK} The object to reach next is the cube if the gripper holds nothing, otherwise the target. Choose the move whose condition holds.", MOVE_CONDITIONS, "choice")}),
    "gripper_cmd": family("3", lambda g: items_3d("gripper_cmd", g), STYLES_3D, {
        "base": (GRIP_Q, GRIP_BASE, "choice"),
        "conditions": (GRIP_Q, GRIP_CONDITIONS, "choice"),
        "match": (f"{TASK} Choose the command for the gripper fingers whose condition holds.", GRIP_CONDITIONS, "choice")}),
}


# A router sends one state to all its questions, so each family cannot keep its own state style. For each style, the wording
# with the best tuning score in the sweep (log 102823), a tie keeping the earlier wording; no hold-out score is used here.
ONE_STATE = {
    "2": {
        "text": {"direction": "compare", "closer": "base", "cube_closer_noul": "base+truth", "next_action": "conditions"},
        "distances": {"direction": "conditions", "closer": "base", "cube_closer_noul": "reworded", "next_action": "conditions"},
        "offsets": {"direction": "compare", "closer": "base", "cube_closer_noul": "base", "next_action": "conditions"},
    },
    "3": {
        "text": {"direction_xy": "described", "above": "reworded", "at_target": "base", "move": "base", "gripper_cmd": "match"},
        "offsets": {"direction_xy": "described", "above": "base", "at_target": "base", "move": "conditions", "gripper_cmd": "conditions"},
    },
}


def run_one_state(engine, log):
    log("\n" + "=" * 100 + "\nONE STATE STYLE PER SECTION: tuning cases / hold-out\n" + "=" * 100)
    for section, styles in ONE_STATE.items():
        for style, choices in styles.items():
            totals = [0, 0, 0, 0]
            log(f"\n  section {section}, state style {style}:")
            for name, w_key in choices.items():
                fam = FAMILIES[name]
                tune, hold = run(engine, fam, fam["wordings"][w_key], style, "tune"), run(engine, fam, fam["wordings"][w_key], style, "holdout")
                for i, value in enumerate((tune["ok"], tune["n"], hold["ok"], hold["n"])):
                    totals[i] += value
                log(f"    {name:<18} {w_key:<12} {tune['acc']:5.1f}% ({tune['ok']}/{tune['n']}) / {hold['acc']:5.1f}% ({hold['ok']}/{hold['n']})  {tune['ms']:4.0f} / {hold['ms']:4.0f} ms")
            log(f"    {'all':<18} {'':<12} {100 * totals[0] / totals[1]:5.1f}% ({totals[0]}/{totals[1]}) / {100 * totals[2] / totals[3]:5.1f}% ({totals[2]}/{totals[3]})")


def run(engine, fam, wording, style, grid):
    """Returns the row of one combination: success, latency and the most common confusions."""
    question, options, qtype = wording
    ok, lat, confusions = 0, [], Counter()
    items = fam["items"](grid)
    for args, threshold, expected in items:
        state = fam["styles"][style](*args)
        q_text = question.format(t=threshold) if threshold is not None else question
        opts = {k: (v.format(t=threshold) if v and threshold is not None else v) for k, v in options.items()} if options else None
        t0 = time.perf_counter()
        ans = ask_semif.ask(engine, state, q_text, opts, qtype)
        lat.append(1000 * (time.perf_counter() - t0))
        if ans["selected"] == expected:
            ok += 1
        else:
            confusions[(expected, ans["selected"])] += 1
    return {"n": len(items), "ok": ok, "acc": 100 * ok / len(items), "ms": statistics.mean(lat), "confusions": confusions}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="*", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--one-state", action="store_true", help="instead of the sweep, score one state style for all the questions of a section")
    parser.add_argument("--model", default=ask_semif.q.HF_REPO_ID)
    parser.add_argument("--revision", default=ask_semif.q.REVISION)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_wording_tuning_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line, flush=True); log_file.write(line + "\n"); log_file.flush()

    log(f"SemIf Qwen3.5-4B (4-bit) wording tuning of test 3, {datetime.datetime.now().isoformat(timespec='seconds')}")
    engine, load_s = ask_semif.load_engine(args.model, args.device, "direct", args.revision)
    warm = ask_semif.ask(engine, "warm-up", "Is this a warm-up?", None, "noul")
    log(f"engine loaded in {load_s:.1f} s, kernels {engine.metadata['kernels']}; warm-up {1000 * warm['model_seconds']:.0f} ms")

    if args.one_state:
        run_one_state(engine, log)
        log(f"\nlog saved to {log_path}")
        log_file.close()
        return

    summary = {}
    for name in args.families:
        fam = FAMILIES[name]
        log("\n" + "=" * 100 + f"\n{name} (section {fam['section']})\n" + "=" * 100)
        for key, (question, options, _) in fam["wordings"].items():
            log(f"  wording {key}: {question}")
            if options:
                log(f"    options: {options}")
        rows = {}
        for w_key, wording in fam["wordings"].items():
            for style in fam["styles"]:
                row = run(engine, fam, wording, style, "tune")
                rows[(w_key, style)] = row
                errors = ", ".join(f"{e!r}->{g!r} x{c}" for (e, g), c in row["confusions"].most_common(3))
                log(f"  {w_key:<16} {style:<13} n={row['n']:>3} accuracy={row['acc']:6.1f}% {row['ms']:5.0f} ms  {errors}")

        # Selection on the tuning cases only: "same facts" and "computed facts" are kept apart; a tie keeps the earlier, simpler wording
        same_facts = {k: v for k, v in rows.items() if k[1] not in COMPUTED_FACTS}
        best_same = max(same_facts, key=lambda k: same_facts[k]["ok"])
        best_any = max(rows, key=lambda k: rows[k]["ok"])
        base_styles = [s for s in fam["styles"] if s not in COMPUTED_FACTS and s not in ("compact", "m_2_decimals")]
        base_keys = [("base", s) for s in base_styles]

        checked = {}
        log("  hold-out:")
        for key in dict.fromkeys(base_keys + [best_same, best_any]):
            checked[key] = run(engine, fam, fam["wordings"][key[0]], key[1], "holdout")
            log(f"    {key[0]:<16} {key[1]:<13} n={checked[key]['n']:>3} accuracy={checked[key]['acc']:6.1f}% {checked[key]['ms']:5.0f} ms")
        summary[name] = dict(section=fam["section"], rows=rows, checked=checked, base_keys=base_keys, best_same=best_same, best_any=best_any)

    # ---- summary ----
    log("\n" + "=" * 100 + "\nSUMMARY: tuning cases / hold-out\n" + "=" * 100)
    log(f"  {'family':<18} {'baseline (test 3)':>20} {'best same facts':>20} {'best with computed':>20}  wording of the best same facts; of the best overall")

    def pair(entry, keys):
        tune_ok = sum(entry["rows"][k]["ok"] for k in keys); tune_n = sum(entry["rows"][k]["n"] for k in keys)
        hold_ok = sum(entry["checked"][k]["ok"] for k in keys); hold_n = sum(entry["checked"][k]["n"] for k in keys)
        return tune_ok, tune_n, hold_ok, hold_n

    def cell(p):
        return f"{100 * p[0] / p[1]:5.1f} / {100 * p[2] / p[3]:5.1f}%"

    totals = {}
    for name, entry in summary.items():
        b, s, a = pair(entry, entry["base_keys"]), pair(entry, [entry["best_same"]]), pair(entry, [entry["best_any"]])
        log(f"  {name:<18} {cell(b):>20} {cell(s):>20} {cell(a):>20}  {'/'.join(entry['best_same'])}; {'/'.join(entry['best_any'])}")
        total = totals.setdefault(entry["section"], {"b": [0, 0, 0, 0], "s": [0, 0, 0, 0], "a": [0, 0, 0, 0]})
        for key, value in (("b", b), ("s", s), ("a", a)):
            # The tuned columns weigh each family like the baseline, which asks text and json where a tuned wording has one style
            share_tune, share_hold = b[1] / value[1], b[3] / value[3]
            for i, weight in zip(range(4), (share_tune, share_tune, share_hold, share_hold)):
                total[key][i] += value[i] * weight
    log("")
    for section, total in sorted(totals.items()):
        log(f"  section {section:<10} {cell(total['b']):>20} {cell(total['s']):>20} {cell(total['a']):>20}")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
