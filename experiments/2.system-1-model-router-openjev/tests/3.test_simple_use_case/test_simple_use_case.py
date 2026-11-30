#!/usr/bin/env python3
"""Progressive use cases for OpenJev-4B (4-bit): can it judge simple robot states?

Four sections, from easy to hard. Every question has a computed ground truth, every request
and answer is logged, and a summary per section is printed at the end. By default the run
stops early when a section is not promising (accuracy below ``--min-accuracy``), so time is
not spent on harder cases that would fail anyway.

0. Non-spatial sanity questions (common sense, counting, sentiment, upstream routing example).
1. 1-D distance, the Laya use case: gripper straight above the cube, only the height matters.
   noul (yes/no), choice (near / far) and score (distance bins), over heights, thresholds,
   state phrasings and question phrasings.
2. 1-D gripper / cube / target on a rail: direction to move, next action, which object is closer.
3. 3-D pick-and-place states written with the conventions of the perception JSON
   (world axes, meters, vocabulary of experiments/4.test-scripts/2.episode-to-3dperception-convertion):
   horizontal direction of the cube, "directly above?", "cube at target?", next expert move.

    .venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py [--sections 0 1 2 3] [--min-accuracy 70] [--no-early-stop]
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

# ask_openjev.py and openjev_4bit.py are in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ask_openjev

# --------------------------------------------------------------------------------------------
# Section 0: non-spatial sanity questions. (state, question, options or None, type, expected)
# --------------------------------------------------------------------------------------------
NON_SPATIAL = [
    ("The customer reports that a card payment appears twice on their statement. They recognize the merchant and made only one purchase.",
     "Which team should handle this request?",
     {"Duplicate payment": "The same purchase has been charged more than once.",
      "Unrecognized payment": "The customer does not recognize the merchant or purchase.",
      "Card delivery": "The customer is waiting for a physical card."}, "choice", "Duplicate payment"),
    ("The traffic light in front of the car shows red.", "What should the car do?", {"stop": None, "go": None}, "choice", "stop"),
    ("The light is switched off and the curtains are closed.", "Is the room bright?", None, "noul", "no"),
    ("The water in the kettle is at 95 degrees Celsius.", "Is the water cold?", None, "noul", "no"),
    ("Tom had 3 apples and ate one of them.", "How many apples does Tom have now?", {"1": None, "2": None, "3": None, "4": None}, "choice", "2"),
    ("Today is Monday.", "Which day is tomorrow?", {"Sunday": None, "Tuesday": None, "Friday": None}, "choice", "Tuesday"),
    ("A box weighs 2 kg and a suitcase weighs 20 kg.", "Which one is heavier?", {"the box": None, "the suitcase": None}, "choice", "the suitcase"),
    ("Review: 'Worst service ever, never again.'", "What is the sentiment of the review?",
     {"positive": None, "negative": None, "neutral": None}, "choice", "negative"),
    ("The glass fell from the table onto a concrete floor.", "Did the glass most likely break?", None, "noul", "yes"),
    ("x = 3", "Is x greater than 5?", None, "noul", "no"),
    ("x = 12", "Is x greater than 5?", None, "noul", "yes"),
    ("a = 7 and b = 4", "Which number is larger?", {"a": None, "b": None}, "choice", "a"),
]

# --------------------------------------------------------------------------------------------
# Section 1: 1-D distance (same design as the Laya experiment)
# --------------------------------------------------------------------------------------------
HEIGHTS_CM = [2, 5, 8, 10, 12, 15, 20, 30, 50]
THRESHOLDS_CM = [11, 20]
STATES_1D = {
    "readme": "The cube rests on the table directly below the robot gripper. The gripper is {h} cm above the cube.",
    "short": "The gripper is {h} cm above the cube.",
    "distance": "The distance between the robot gripper and the cube is {h} cm.",
    "numeric": "gripper_to_cube_distance_cm = {h}",
    "meters": "The gripper is {m} m above the cube.",
}
NOUL_QUESTIONS_1D = {  # positive=True when "yes" means "within the threshold"
    "within": ("Is the cube within {t} cm of the gripper?", True),
    "less_than": ("Is the gripper less than {t} cm away from the cube?", True),
    "reachable": ("The gripper can grasp the cube only if it is closer than {t} cm. Can it grasp the cube now?", True),
    "farther": ("Is the gripper more than {t} cm away from the cube?", False),
}
SCORE_BINS = [(0, 5, "0-5 cm"), (5, 10, "5-10 cm"), (10, 20, "10-20 cm"), (20, 40, "20-40 cm"), (40, 1e9, "more than 40 cm")]

# --------------------------------------------------------------------------------------------
# Section 2: 1-D rail with gripper, cube and target (positions in cm from the left end)
# --------------------------------------------------------------------------------------------
RAIL_GRIPPER = [0, 10, 30, 50, 70, 90]
RAIL_CUBE = [10, 50, 90]
RAIL_TARGET = [30, 70]
AT_CM = 2  # "at the same place" tolerance


def rail_state(g, c, t, holding, phrasing):
    if phrasing == "text":
        hold = "holding the cube" if holding else "open and holding nothing"
        cube = f"The cube is in the gripper, at {c} cm." if holding else f"The cube is on the rail at {c} cm."
        return (f"A robot gripper, a cube and a target marker are on a straight rail. Positions are measured in cm "
                f"from the left end of the rail. The gripper is at {g} cm and is {hold}. {cube} The target is at {t} cm.")
    return json.dumps({"rail_positions_cm": {"gripper": g, "cube": c, "target": t},
                       "gripper_state": "holding_cube" if holding else "open_empty", "left_end_cm": 0, "right_end_cm": 100})


def rail_cases():
    """(state_key, g, c, t, holding, questions) with questions = list of (key, question, options, type, expected)."""
    cases = []
    for holding in (False, True):
        for g in RAIL_GRIPPER:
            for t in RAIL_TARGET:
                for c in (RAIL_CUBE if not holding else [g]):
                    qs = []
                    goal = t if holding else c
                    if not holding:
                        d = c - g
                        qs.append(("direction", "In which direction should the gripper move to reach the cube?",
                                   {"left": "toward smaller positions", "right": "toward larger positions",
                                    "stay": "the gripper is already at the cube"}, "choice",
                                   "stay" if abs(d) <= AT_CM else ("right" if d > 0 else "left")))
                        qs.append(("closer", "Which object is closer to the gripper?", {"the cube": None, "the target": None}, "choice",
                                   "the cube" if abs(c - g) < abs(t - g) else "the target"))
                        qs.append(("cube_closer_noul", "Is the cube closer to the gripper than the target is?", None, "noul",
                                   "yes" if abs(c - g) < abs(t - g) else "no"))
                    at_goal = abs(goal - g) <= AT_CM
                    if not holding:
                        expected = "grasp the cube" if at_goal else "move toward the cube"
                    else:
                        expected = "release the cube" if at_goal else "move toward the target"
                    qs.append(("next_action", "The task is to pick the cube and place it on the target. What should the robot do next?",
                               {"move toward the cube": None, "grasp the cube": None, "move toward the target": None, "release the cube": None},
                               "choice", expected))
                    cases.append((g, c, t, holding, qs))
    return cases


# --------------------------------------------------------------------------------------------
# Section 3: 3-D pick-and-place states (perception JSON conventions: world axes, meters)
# --------------------------------------------------------------------------------------------
TABLE_Z = 0.02
DIRECTIONS_XY = ["+x", "+x+y", "+y", "-x+y", "-x", "-x-y", "-y", "+x-y", "centered"]


def direction_xy(dx, dy):
    if math.hypot(dx, dy) < 0.01:
        return "centered"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return DIRECTIONS_XY[int(round(angle / 45)) % 8]


def expert_move(g, c, t, holding):
    """Simple pick-and-place policy -> (move, gripper) in the expert_action vocabulary."""
    if not holding:
        if math.hypot(t[0] - c[0], t[1] - c[1]) <= 0.01 and abs(c[2] - TABLE_Z) < 0.005:
            return "hold_position", "neutral"  # cube already placed on the target: task done
        dx, dy, dz = c[0] - g[0], c[1] - g[1], g[2] - c[2]
        if math.hypot(dx, dy) > 0.01:
            return "move_xy", "neutral"
        if dz > 0.02:
            return "move_down", "neutral"
        return "hold_position", "close"
    dx, dy = t[0] - g[0], t[1] - g[1]
    above_target = math.hypot(dx, dy) <= 0.01
    if not above_target:
        return ("move_xy", "neutral") if g[2] >= 0.10 else ("move_up", "neutral")
    if g[2] - TABLE_Z > 0.02:
        return "move_down", "neutral"
    return "hold_position", "open"


# (gripper xyz, cube xyz, target xyz, holding) covering the phases of an episode
T3 = (0.454, -0.068, TABLE_Z)
CASES_3D = [
    ((0.425, 0.000, 0.275), (0.397, 0.164, TABLE_Z), T3, False),   # start: cube far in +y, gripper high
    ((0.300, -0.068, 0.200), (0.397, 0.164, TABLE_Z), T3, False),  # cube in +x+y
    ((0.397, 0.164, 0.200), (0.397, 0.164, TABLE_Z), T3, False),   # centered above cube, high -> move_down
    ((0.397, 0.164, 0.060), (0.397, 0.164, TABLE_Z), T3, False),   # centered, 4 cm above -> move_down
    ((0.397, 0.164, 0.025), (0.397, 0.164, TABLE_Z), T3, False),   # at the cube -> close
    ((0.397, 0.164, 0.030), (0.397, 0.164, 0.030), T3, True),      # holding, low, not above target -> move_up
    ((0.397, 0.164, 0.150), (0.397, 0.164, 0.150), T3, True),      # holding, high, target in +x-y -> move_xy
    ((0.454, 0.100, 0.150), (0.454, 0.100, 0.150), T3, True),      # holding, target in -y -> move_xy
    ((0.454, -0.068, 0.150), (0.454, -0.068, 0.150), T3, True),    # holding above target, high -> move_down
    ((0.454, -0.068, 0.060), (0.454, -0.068, 0.060), T3, True),    # holding above target, 4 cm -> move_down
    ((0.454, -0.068, 0.025), (0.454, -0.068, 0.025), T3, True),    # cube at target height -> open
    ((0.500, -0.068, 0.200), (0.600, -0.068, TABLE_Z), T3, False), # cube in +x
    ((0.500, 0.000, 0.200), (0.400, -0.100, TABLE_Z), T3, False),  # cube in -x-y
    ((0.454, -0.068, 0.250), (0.454, -0.068, TABLE_Z), T3, False), # gripper above target, cube placed at target, not holding
]


def state_3d(g, c, t, holding, phrasing):
    cm = lambda v: f"{100 * v:.1f} cm"
    if phrasing == "text":
        grip = "holding the cube" if holding else "open, holding nothing"
        where = "in the gripper" if holding else ("on the table" if abs(c[2] - TABLE_Z) < 0.005 else "lifted")
        return (f"World coordinates in meters: x and y are horizontal, z is vertical (up). The table surface is at z = 0.02. "
                f"The gripper is at ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f}) and is {grip}. "
                f"The cube is {where} at ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}). "
                f"The target is on the table at ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}). "
                f"Horizontal gripper-to-cube distance {cm(math.hypot(c[0] - g[0], c[1] - g[1]))}, "
                f"vertical gripper-to-cube offset {cm(g[2] - c[2])}, "
                f"horizontal cube-to-target distance {cm(math.hypot(t[0] - c[0], t[1] - c[1]))}.")
    return json.dumps({
        "conventions": "world axes, meters, z up, table at z=0.02",
        "gripper": {"position_xyz": [round(v, 3) for v in g], "state": "holding" if holding else "open"},
        "cube": {"position_xyz": [round(v, 3) for v in c], "state": "lifted" if holding else "on_table"},
        "target": {"position_xyz": [round(v, 3) for v in t]},
        "cube_rel_gripper": {"delta_xyz": [round(c[i] - g[i], 3) for i in range(3)],
                             "distance_xy": round(math.hypot(c[0] - g[0], c[1] - g[1]), 3), "dz": round(c[2] - g[2], 3)},
        "target_rel_cube": {"distance_xy": round(math.hypot(t[0] - c[0], t[1] - c[1]), 3)},
    })


def questions_3d(g, c, t, holding):
    dx, dy = c[0] - g[0], c[1] - g[1]
    move, grip = expert_move(g, c, t, holding)
    at_target = math.hypot(t[0] - c[0], t[1] - c[1]) <= 0.01 and abs(c[2] - TABLE_Z) < 0.005
    qs = [
        ("direction_xy", "Seen from the gripper, in which horizontal direction (world axes) is the cube?",
         {d: None for d in DIRECTIONS_XY}, "choice", direction_xy(dx, dy)),
        ("above", "Is the gripper directly above the cube (within 1 cm horizontally)?", None, "noul",
         "yes" if math.hypot(dx, dy) < 0.01 else "no"),
        ("at_target", "Is the cube placed on the target?", None, "noul", "yes" if at_target else "no"),
        ("move", "The task is to pick the cube and place it on the target. What is the next move of the gripper?",
         {"move_xy": "move horizontally", "move_down": "move down", "move_up": "move up", "hold_position": "do not move"},
         "choice", move),
        ("gripper_cmd", "What should the gripper fingers do now?",
         {"close": "close to grasp", "open": "open to release", "neutral": "keep as they are"}, "choice", grip),
    ]
    return qs


# --------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, engine, log):
        self.engine, self.log = engine, log
        self.results = defaultdict(list)   # (section, variant) -> list of (ok, p_selected)
        self.latencies = defaultdict(list)  # section -> seconds

    def ask(self, section, variant, state, question, options, qtype, expected, show_state=True):
        t0 = time.perf_counter()
        ans = ask_openjev.ask(self.engine, state, question, options, qtype)
        dt = time.perf_counter() - t0
        ok = ans["selected"] == expected
        for key in (variant, "all"):
            self.results[(section, key)].append((ok, ans["probability"]))
        self.latencies[section].append(dt)
        if show_state:
            self.log(f"  state: {state}")
        probs = ", ".join(f"{k}={v:.3f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:4])
        self.log(f"  Q[{qtype}]: {question}")
        self.log(f"    expected={expected!r:<24} got={ans['selected']!r:<24} p={ans['probability']:.3f}  "
                 f"{'OK' if ok else 'WRONG'}  ({probs}) {1000 * dt:.0f} ms")
        return ok

    def accuracy(self, section):
        rows = self.results.get((section, "all"), [])
        return 100 * sum(ok for ok, _ in rows) / len(rows) if rows else float("nan")


def score_bin(h):
    for i, (lo, hi, _) in enumerate(SCORE_BINS):
        if lo <= h < hi:
            return i
    raise ValueError(h)


def run_section_0(r):
    r.log("=" * 100); r.log("0. non-spatial sanity questions"); r.log("=" * 100)
    for state, question, options, qtype, expected in NON_SPATIAL:
        r.ask("0", qtype, state, question, options, qtype, expected)


def run_section_1(r):
    r.log("=" * 100); r.log("1. 1-D distance: gripper straight above the cube (Laya use case)"); r.log("=" * 100)
    for t in THRESHOLDS_CM:
        for state_key, state_tpl in STATES_1D.items():
            for q_key, (q_tpl, positive) in NOUL_QUESTIONS_1D.items():
                r.log(f"\n[noul] threshold={t} cm  state={state_key}  question={q_key}")
                for h in HEIGHTS_CM:
                    state = state_tpl.format(h=h, m=h / 100)
                    expected = "yes" if ((h < t) if positive else (h > t)) else "no"
                    r.ask("1", f"noul question={q_key}", state, q_tpl.format(t=t), None, "noul", expected, show_state=False)
                    r.results[("1", f"noul state={state_key}")].append(r.results[("1", "all")][-1])
    for t in THRESHOLDS_CM:
        for state_key, state_tpl in STATES_1D.items():
            r.log(f"\n[choice near/far] threshold={t} cm  state={state_key}")
            options = {"near": f"closer than {t} cm", "far": f"farther than {t} cm"}
            for h in HEIGHTS_CM:
                state = state_tpl.format(h=h, m=h / 100)
                r.ask("1", "choice near/far", state, "How far is the cube from the gripper?", options, "choice",
                      "near" if h < t else "far", show_state=False)
    bins = {label: None for _, _, label in SCORE_BINS}
    for state_key, state_tpl in STATES_1D.items():
        r.log(f"\n[score bins] state={state_key}")
        for h in HEIGHTS_CM:
            state = state_tpl.format(h=h, m=h / 100)
            r.ask("1", "score bins", state, "How far is the gripper from the cube?", bins, "score",
                  SCORE_BINS[score_bin(h)][2], show_state=False)


def run_section_2(r):
    r.log("=" * 100); r.log("2. 1-D rail: gripper, cube and target"); r.log("=" * 100)
    for phrasing in ("text", "json"):
        for g, c, t, holding, qs in rail_cases():
            r.log(f"\n[rail/{phrasing}] gripper={g} cube={c} target={t} holding={holding}")
            state = rail_state(g, c, t, holding, phrasing)
            r.log(f"  state: {state}")
            for key, question, options, qtype, expected in qs:
                r.ask("2", f"{key} ({phrasing})", state, question, options, qtype, expected, show_state=False)
                r.results[("2", key)].append(r.results[("2", "all")][-1])


def run_section_3(r):
    r.log("=" * 100); r.log("3. 3-D pick-and-place states (perception conventions)"); r.log("=" * 100)
    for phrasing in ("text", "json"):
        for g, c, t, holding in CASES_3D:
            r.log(f"\n[3d/{phrasing}] gripper={g} cube={c} target={t} holding={holding}")
            state = state_3d(g, c, t, holding, phrasing)
            r.log(f"  state: {state}")
            for key, question, options, qtype, expected in questions_3d(g, c, t, holding):
                r.ask("3", f"{key} ({phrasing})", state, question, options, qtype, expected, show_state=False)
                r.results[("3", key)].append(r.results[("3", "all")][-1])


SECTIONS = {"0": run_section_0, "1": run_section_1, "2": run_section_2, "3": run_section_3}
CHANCE = {"0": "~40 % (mix of 2-4 options)", "1": "50 % noul/choice, 20 % score", "2": "~35 % (2-4 options)", "3": "~30 % (2-9 options)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sections", nargs="*", default=list(SECTIONS), choices=list(SECTIONS))
    parser.add_argument("--min-accuracy", type=float, default=70.0, help="stop after a section below this accuracy (%%)")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--model", default=ask_openjev.q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="expanded", choices=["expanded", "shared_prefix", "auto"])
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_simple_use_case_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"OpenJev-4B (4-bit) simple use cases, {datetime.datetime.now().isoformat(timespec='seconds')}")
    engine, load_s = ask_openjev.load_engine(args.model, args.device, args.execution_mode)
    log(f"engine loaded in {load_s:.1f} s, execution mode {engine.execution_mode}, device {args.device}")
    warm = ask_openjev.ask(engine, "warm-up", "Is this a warm-up?", None, "noul")
    log(f"warm-up predict: {1000 * warm['model_seconds']:.0f} ms")
    log()

    r = Runner(engine, log)
    stopped = None
    for section in args.sections:
        SECTIONS[section](r)
        acc = r.accuracy(section)
        log(f"\n>>> section {section}: accuracy {acc:.1f} % over {len(r.results[(section, 'all')])} questions "
            f"(chance {CHANCE[section]})\n")
        if not args.no_early_stop and acc < args.min_accuracy and section != args.sections[-1]:
            stopped = section
            log(f">>> early stop: section {section} is below {args.min_accuracy:.0f} %, the harder sections are skipped "
                f"(use --no-early-stop to force them)\n")
            break

    log("=" * 100); log("SUMMARY"); log("=" * 100)
    log("accuracy = share of correct answers; mean p = average probability given to the selected option")
    log(f"  {'section':<8} {'variant':<32} {'n':>4} {'accuracy':>9} {'mean p':>7}")
    for (section, variant), rows in sorted(r.results.items(), key=lambda kv: (kv[0][0], kv[0][1] != "all", kv[0][1])):
        acc = 100 * sum(ok for ok, _ in rows) / len(rows)
        log(f"  {section:<8} {variant:<32} {len(rows):>4} {acc:>8.1f}% {statistics.mean(p for _, p in rows):>7.3f}")
    log()
    log("latency per question (end to end, including request serialization):")
    for section, lat in r.latencies.items():
        ms = sorted(1000 * x for x in lat)
        p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
        log(f"  section {section}: n={len(ms)} mean={statistics.mean(ms):.0f} ms median={statistics.median(ms):.0f} ms p95={p95:.0f} ms")
    if stopped is not None:
        log(f"\nearly stop after section {stopped}")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
