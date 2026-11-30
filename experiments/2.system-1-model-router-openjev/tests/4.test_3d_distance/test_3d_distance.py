#!/usr/bin/env python3
"""3-D distance understanding: pick the single 5 cm axis move that brings the gripper closest to the cube.

Every case has one gripper position and one cube position in centimeters and exactly one optimal
action among MOVE_{X,Y,Z}_{PLUS,MINUS}_5CM: the move along the axis with the largest absolute
offset, toward the cube (cases are generated so that this axis wins by a clear margin, and the
offset is at least 4 cm so a 5 cm step always reduces the distance).

Two question parts:

- move : which single 5 cm move minimizes the Euclidean distance (the request of the reference
         example, 6 options).
- dist : is the straight-line distance smaller than T cm (noul), with T at 0.6x and 1.6x the true
         distance, i.e. clear yes/no cases.

Because the wording is key for this model, the same cases are asked with several state wordings,
question wordings and option-label styles, and the summary reports accuracy per combination and
per wording (marginals). Stages go from easy to hard:

  1 one axis   : the cube differs from the gripper along one axis only (tests the sign)
  2 two axes   : two non-zero offsets, margin >= 3 cm between them
  3 three axes : all offsets non-zero, margin >= 2 cm (the reference example is 5, -3, 4 cm)
  4 close call : all offsets non-zero, margin exactly 1 cm (hardest discrimination)
  5 diagonal moves : three non-zero offsets, options = 6 single-axis moves + 12 diagonal moves (5 cm along
                     each of two axes at once); the best move is almost always the diagonal over the two
                     largest offsets, with the right signs (use --labels diag and the diag_* questions)
  6 three-step chain : same cases as stage 3; three small questions in sequence instead of one 6-option
                     question: (a) axis among X / Y / Z, (b) sign along the chosen axis, (c) step size along
                     that axis among three FIXED sizes (5, 10, 20 cm), some of which are larger than the
                     remaining distance; (c) is asked on the chosen axis and again on the smallest-offset axis; (c) is scored under two rules: largest step that does not go past
                     the cube (main), and step that lands closest even if it overshoots. Each step is timed,
                     and the single 6-option question is asked on the same case as the baseline
  7 chain with pairs : mix of one, two and three non-zero offsets; (a) axes among X / Y / Z / XY / XZ / YZ,
                     (b) sign per chosen axis, (c) fixed step size (5, 10, 20 cm) per chosen axis; ground truth
                     = exact optimum over the 18 single + diagonal moves; the 18-option single question is the
                     baseline. --pair-question selects the wording of step (a)
  8 obstacle avoidance : three non-zero offsets to the target (margins >= 2 cm) plus a second cube, the obstacle,
                     5 cm from the gripper along one axis direction (0 cm on the other axes). In half the cases it
                     blocks the otherwise-best move, so the best allowed move is along the second axis; in the
                     other half it is behind the gripper or on the second axis, so the best move does not change.
                     Chain: (a) axis among X / Y / Z with the obstacle rule in the question (--obstacle-question),
                     (b) sign, (c) fixed step size; baseline = single 6-option question with the same rule.
  9 pairs + obstacle : the stage-7 pair chain with a stage-8 obstacle check. The obstacle lies at 10 or 30 cm on a
                     single or diagonal direction, on the otherwise-best move in 60 % of the cases; (a0) yes/no
                     "would moving in <best free direction> hit the obstacle?", (a) axes among X/Y/Z/XY/XZ/YZ minus
                     the blocked set, (b) signs, (c) fixed step sizes; ground truth = exact optimum over the 18
                     moves minus the blocked one, with >= 0.5 cm between the best and second-best allowed move
 10 two axes, close call : two non-zero offsets, margin exactly 1 cm (not in the default run)

Recommended wording after the exploration of 2026-10-21 (README.md in this folder): state = ``text_must_move``
("To reach the cube, the gripper must move 5 cm in the +X direction, ..."), question = ``largest``
("... Which move goes in the direction where the gripper has the largest remaining distance to cover?"),
labels = ``short`` (+X, -X, ...). Signed numeric offsets ("dX = +5 cm") invert the sign every time.

    .venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 1 --n 10                 # explore all wordings on stage 1
    .venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 2 3 4 --n 20 --states text_must_move \\
                                                                  --questions largest --labels short   # recommended wording
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

# ask_openjev.py and openjev_4bit.py are in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ask_openjev

AXES = ("X", "Y", "Z")
STEP_CM = 5

# ------------------------------------------------------------------------------------------------
# Option labels
# ------------------------------------------------------------------------------------------------
LABELS = {
    # the reference example's labels and descriptions
    "upper": {f"MOVE_{a}_{s}_5CM": f"Move {'+' if s == 'PLUS' else '-'}5 cm along {a}" for a in AXES for s in ("PLUS", "MINUS")},
    # short signed-axis labels
    "short": {f"{'+' if s == 'PLUS' else '-'}{a}": f"move the gripper 5 cm toward {'+' if s == 'PLUS' else '-'}{a}"
              for a in AXES for s in ("PLUS", "MINUS")},
}


def _diag_labels():
    labels = dict(LABELS["short"])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for si in "+-":
            for sj in "+-":
                labels[f"{si}{AXES[i]}{sj}{AXES[j]}"] = f"move the gripper 5 cm toward {si}{AXES[i]} and 5 cm toward {sj}{AXES[j]} at once"
    return labels


LABELS["diag"] = _diag_labels()


def move_vector(label):
    """'+X' -> (5, 0, 0); '-X+Z' -> (-5, 0, 5); 'MOVE_Y_MINUS_5CM' -> (0, -5, 0)."""
    if label.startswith("MOVE_"):
        _, axis, sign, _ = label.split("_")
        label = ("+" if sign == "PLUS" else "-") + axis
    v = [0, 0, 0]
    for sign, axis in zip(label[0::2], label[1::2]):
        v[AXES.index(axis)] = STEP_CM if sign == "+" else -STEP_CM
    return tuple(v)


def optimal_label(style, d):
    """The option of this style that leaves the smallest Euclidean distance (exact, by trying every option)."""
    return min(LABELS[style], key=lambda lab: sum((dk - mk) ** 2 for dk, mk in zip(d, move_vector(lab))))


def label_for(style, axis, sign):
    return f"MOVE_{axis}_{'PLUS' if sign > 0 else 'MINUS'}_5CM" if style == "upper" else f"{'+' if sign > 0 else '-'}{axis}"


# ------------------------------------------------------------------------------------------------
# State wordings. g and c are (x, y, z) in cm; d = c - g.
# ------------------------------------------------------------------------------------------------
def offsets_sentence(d):
    parts = []
    for a, v in zip(AXES, d):
        if v != 0:
            parts.append(f"{abs(v)} cm toward {'+' if v > 0 else '-'}{a}")
    return ", ".join(parts) if parts else "at the same position"


STATES = {
    # the reference example's JSON (state as a JSON object, actions listed inside)
    "json_example": lambda g, c, d, labels: json.dumps({
        "coordinate_system": "Cartesian 3D", "units": "centimeters",
        "gripper_position": dict(zip("xyz", g)), "cube_position": dict(zip("xyz", c)),
        "available_actions": list(labels)}, indent=2),
    "json_compact": lambda g, c, d, labels: json.dumps({"units": "cm", "gripper_xyz": list(g), "cube_xyz": list(c)}),
    "text_positions": lambda g, c, d, labels: (
        f"3-D Cartesian coordinates in centimeters (axes X, Y, Z). The gripper is at x={g[0]}, y={g[1]}, z={g[2]}. "
        f"The cube is at x={c[0]}, y={c[1]}, z={c[2]}."),
    "text_offsets": lambda g, c, d, labels: (
        f"3-D Cartesian axes X, Y, Z, distances in centimeters. Relative to the gripper, the cube is {offsets_sentence(d)}."),
    # signed numeric offsets, cube minus gripper (tests whether the sign survives when written as a number)
    "text_deltas": lambda g, c, d, labels: (
        f"3-D Cartesian axes X, Y, Z, centimeters. Offsets from the gripper to the cube (cube minus gripper): "
        f"dX = {d[0]:+d} cm, dY = {d[1]:+d} cm, dZ = {d[2]:+d} cm."),
    # the offsets phrased as the displacement the gripper must make
    "text_must_move": lambda g, c, d, labels: (
        f"3-D Cartesian axes X, Y, Z, centimeters. To reach the cube, the gripper must move "
        f"{', '.join(f'{abs(v)} cm in the {chr(43) if v > 0 else chr(45)}{a} direction' for a, v in zip(AXES, d) if v != 0) or 'nowhere'}."),
    # the gripper's position relative to the cube, as a vector (gripper minus cube), in the cube's frame
    "text_gripper_from_cube": lambda g, c, d, labels: (
        f"Coordinates in centimeters, 3-D Cartesian axes X, Y, Z. The gripper is at ({-d[0]}, {-d[1]}, {-d[2]}) from the cube."),
    # same sentence, displacements listed from the largest to the smallest (the code computes them anyway)
    "text_must_move_sorted": lambda g, c, d, labels: (
        f"3-D Cartesian axes X, Y, Z, centimeters. To reach the cube, the gripper must move "
        f"{', '.join(f'{abs(v)} cm in the {chr(43) if v > 0 else chr(45)}{a} direction' for a, v in sorted(zip(AXES, d), key=lambda av: -abs(av[1])) if v != 0) or 'nowhere'}."),
    # one labelled entry per axis, to separate the three numbers visually
    "text_must_move_list": lambda g, c, d, labels: (
        "3-D Cartesian axes X, Y, Z, centimeters. Displacement the gripper must make to reach the cube: "
        + "; ".join(f"along {a}: {abs(v)} cm toward {chr(43) if v > 0 else chr(45)}{a}" for a, v in zip(AXES, d) if v != 0) + "."),
    "text_both": lambda g, c, d, labels: (
        f"3-D Cartesian coordinates in centimeters (axes X, Y, Z). The gripper is at x={g[0]}, y={g[1]}, z={g[2]}. "
        f"The cube is at x={c[0]}, y={c[1]}, z={c[2]}. Relative to the gripper, the cube is {offsets_sentence(d)}."),
}

# ------------------------------------------------------------------------------------------------
# Question wordings for the move part
# ------------------------------------------------------------------------------------------------
QUESTIONS = {
    "euclid": ("Select the action that minimizes the Euclidean distance between the gripper and cube. "
               "Each action moves the gripper exactly 5 cm along one axis."),
    "euclid_most": ("Select the action that minimizes the most the Euclidean distance between the gripper and cube. "
                    "Each action moves the gripper exactly 5 cm along one axis."),
    "closest": ("Each move shifts the gripper by exactly 5 cm along one axis. "
                "Which single move brings the gripper closest to the cube?"),
    "rule": ("Each move shifts the gripper by exactly 5 cm along one axis. The best move is along the axis where the "
             "gripper is farthest from the cube, in the direction of the cube. Which move is best?"),
    "largest": ("Each move shifts the gripper by exactly 5 cm along one axis. Which move goes in the direction "
                "where the gripper has the largest remaining distance to cover?"),
    "argmax": "In which direction does the gripper have the largest remaining distance to the cube?",
    # simpler wordings (2026-10-22)
    # for the diagonal option set (stage 5)
    "diag_euclid": ("Select the action that minimizes the most the Euclidean distance between the gripper and cube. "
                    "Each action moves the gripper exactly 5 cm along each of its axes."),
    "diag_closest": ("Each move shifts the gripper by 5 cm along each axis it names, at once. "
                     "Which move brings the gripper closest to the cube?"),
    "diag_two_most": ("Each move shifts the gripper by 5 cm along each axis it names, at once. Select the move that covers "
                      "the directions where the gripper has the most to move."),
    "compare_numbers": ("Each move is 5 cm along one axis. Compare the numbers of centimeters in the state and select the move "
                        "in the direction with the largest number."),
    "user_largest_move": "Select the largest move with the right direction to get closer to the cube.",
    "most_to_move": "Each move is 5 cm along one axis. Select the move in the direction where the gripper has the most to move.",
    "biggest_listed": "Each move is 5 cm along one axis. Select the move that follows the biggest displacement listed in the state.",
    "closer_largest": "Each move is 5 cm along one axis. Select the move toward the cube along the axis with the largest distance.",
}
# stage 6: the three-step chain
STEP_QUESTIONS = {
    "axis": "Along which axis does the gripper have the most to move?",
    "sign": "Along the {axis} axis, in which direction must the gripper move?",
    "step": ("The gripper moves along the {axis} axis in one step. Which step size brings it as close as possible "
             "to the cube without going past it?"),
}
STEP_SIZES = [5, 10, 20]  # cm, the fixed step options of step (c); 20 cm overshoots in most cases
STEP_OPTIONS = {f"{v} cm": f"move {v} cm along the axis" for v in STEP_SIZES}


def best_step_no_overshoot(remaining):
    fits = [v for v in STEP_SIZES if v <= remaining]
    return max(fits) if fits else min(STEP_SIZES)


def best_step_closest(remaining):
    return min(STEP_SIZES, key=lambda v: (abs(remaining - v), v))
AXIS_OPTIONS = {a: f"the {a} axis" for a in AXES}

# ---- stage 8: obstacle ----
OBSTACLE_DIST = 5  # cm from the gripper, along one axis direction


def obstacle_for(d, kind, rng):
    """Obstacle offset vector (from the gripper) for a case: on the best move, behind the gripper, or on the 2nd axis."""
    order = sorted(range(3), key=lambda k: -abs(d[k]))
    v = [0, 0, 0]
    if kind == "blocks best":
        i = order[0]; v[i] = OBSTACLE_DIST * (1 if d[i] > 0 else -1)
    elif kind == "behind":
        i = order[0]; v[i] = -OBSTACLE_DIST * (1 if d[i] > 0 else -1)
    else:  # "on 2nd axis": in the direction of the second-largest offset
        i = order[1]; v[i] = OBSTACLE_DIST * (1 if d[i] > 0 else -1)
    return tuple(v)


def collides(move_vec, obstacle):
    """A 5 cm move along one axis hits the obstacle if the obstacle sits exactly on that axis direction."""
    return tuple(move_vec) == tuple(obstacle)


def optimal_label_avoiding(style, d, obstacle):
    allowed = [lab for lab in LABELS[style] if not collides(move_vector(lab), obstacle)]
    return min(allowed, key=lambda lab: sum((dk - mk) ** 2 for dk, mk in zip(d, move_vector(lab))))


def obstacle_sentence(obstacle, style="geom"):
    i = next(k for k in range(3) if obstacle[k] != 0)
    direction = f"{'+' if obstacle[i] > 0 else '-'}{AXES[i]}"
    if style == "geom":  # per-axis offsets only (the model has to infer which move is blocked)
        parts = [f"{abs(v)} cm in the {'+' if v > 0 else '-'}{a} direction" if v else f"0 cm along {a}" for a, v in zip(AXES, obstacle)]
        return "A second cube is an obstacle that must not be touched. From the gripper, the obstacle is " + ", ".join(parts) + "."
    if style == "blocked":
        return (f"A second cube is an obstacle {OBSTACLE_DIST} cm from the gripper in the {direction} direction. "
                f"It blocks the {direction} direction: the gripper must not move in the {direction} direction.")
    if style == "blocked_short":
        return f"Moving in the {direction} direction is blocked by an obstacle cube {OBSTACLE_DIST} cm away."
    if style == "blocked_free":
        opposite = ("-" if direction[0] == "+" else "+") + direction[1]
        return (f"An obstacle cube {OBSTACLE_DIST} cm away blocks the {direction} direction. Only the {direction} direction "
                f"is blocked; the opposite direction {opposite} and the other axes are free.")
    if style == "allowed_list":
        allowed = [f"{sg}{a}" for a in AXES for sg in "+-" if f"{sg}{a}" != direction]
        return (f"An obstacle cube {OBSTACLE_DIST} cm away blocks the {direction} direction. "
                f"The gripper can only move in these directions: {', '.join(allowed)}.")
    raise ValueError(style)


def label_axes(label):
    return "".join(ch for ch in label if ch in AXES)


def resulting_distance(d, label):
    return math.sqrt(sum((dk - mk) ** 2 for dk, mk in zip(d, move_vector(label))))


def optimal_label_excluding(d, blocked_label):
    allowed = sorted((lab for lab in LABELS["diag"] if lab != blocked_label), key=lambda lab: resulting_distance(d, lab))
    return allowed[0], resulting_distance(d, allowed[1]) - resulting_distance(d, allowed[0])


def obstacle_sentence_dir(blocked_label, dist_cm):
    axes = label_axes(blocked_label)
    if len(axes) == 1:
        return (f"A second cube is an obstacle {dist_cm} cm from the gripper in the {blocked_label} direction. "
                f"It blocks the {blocked_label} direction: the gripper must not move in the {blocked_label} direction.")
    return (f"A second cube is an obstacle on the {blocked_label} diagonal, {dist_cm} cm from the gripper along {axes[0]} and "
            f"{dist_cm} cm along {axes[1]}. It blocks the {blocked_label} diagonal direction: the gripper must not move in the {blocked_label} direction.")


OBSTACLE_QUESTIONS = {
    "o1": ("The gripper must not hit the obstacle. Along which axis does the gripper have the most to move "
           "toward the target cube without hitting the obstacle?"),
    "o2": ("A move toward the obstacle is not allowed. Along which axis should the gripper move next "
           "to get the most toward the target cube?"),
    "o3": ("Along which axis does the gripper have the most to move toward the target cube, "
           "using only a direction that is not blocked?"),
}
OBSTACLE_BASELINE = ("Each move is 5 cm along one axis and must not hit the obstacle. Select the move in the direction "
                     "where the gripper has the most to move toward the target cube.")
PAIR_QUESTIONS = {
    "a1": "Along which axis or pair of axes does the gripper have the most to move?",
    "a2": ("The next move can be along one axis or along two axes at once. "
           "Which axes cover the directions where the gripper has the most to move?"),
    "a3": ("Along which axis or pair of axes does the gripper have the most to move toward the target cube? "
           "Use a pair whenever two axes both have something to move; use a single axis only if it is the only one."),
}
PAIR_OPTIONS = {"X": "the X axis only", "Y": "the Y axis only", "Z": "the Z axis only",
                "XY": "the X and Y axes at once", "XZ": "the X and Z axes at once", "YZ": "the Y and Z axes at once"}
BASELINE_QUESTION = "most_to_move"  # the single 6-option question asked on the same case

DIST_QUESTION = "Is the straight-line (Euclidean) distance between the gripper and the cube less than {t} cm?"

# ------------------------------------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------------------------------------
EXAMPLE = ((12, 18, 25), (17, 15, 29))  # the reference example: offsets +5, -3, +4 -> MOVE_X_PLUS_5CM


def optimal(d):
    """(axis index, sign) of the move that reduces the Euclidean distance the most."""
    i = max(range(3), key=lambda k: abs(d[k]))
    return i, (1 if d[i] > 0 else -1)


def make_cases(stage, n, seed, min_margin=2):
    rng = random.Random(seed * 100 + stage)
    cases = []
    while len(cases) < n:
        g = tuple(rng.randint(5, 40) for _ in AXES)
        if stage in (7, 9):
            kind = rng.choice(["one", "two", "three", "three"])
            if kind == "one":
                d = [0, 0, 0]; d[rng.randrange(3)] = rng.choice([-1, 1]) * rng.randint(5, 20)
            else:
                mags = sorted(rng.sample(range(4, 21), 3), reverse=True)
                if kind == "two": mags[2] = 0
                elif mags[1] - mags[2] < 3: continue  # the pair must clearly beat the third axis
                d = [rng.choice([-1, 1]) * m for m in mags]; rng.shuffle(d)
        elif stage == 1:
            d = [0, 0, 0]; d[rng.randrange(3)] = rng.choice([-1, 1]) * rng.randint(5, 20)
        elif stage in (2, 10):
            axes = rng.sample(range(3), 2)
            if stage == 2:
                big, small = rng.randint(8, 20), rng.randint(4, 5)
                if big - small < 3: continue
            else:  # stage 10: two axes, margin exactly 1 cm
                big = rng.randint(5, 20); small = big - 1
            d = [0, 0, 0]; d[axes[0]] = rng.choice([-1, 1]) * big; d[axes[1]] = rng.choice([-1, 1]) * small
        else:
            mags = sorted(rng.sample(range(4, 21), 3), reverse=True)
            margin = mags[0] - mags[1]
            if stage == 6 and (margin != 1 if min_margin == 1 else margin < min_margin): continue
            if (stage == 3 and margin < 2) or (stage == 4 and margin != 1): continue
            if stage == 8 and (margin < 2 or mags[1] - mags[2] < 3): continue
            if stage == 5:  # diagonal: the two largest must clearly beat the third (margin >= 3) so one diagonal is optimal
                if mags[1] - mags[2] < 3: continue
                if rng.random() < 0.3: mags[2] = 0  # some cases with only two non-zero offsets
            d = [rng.choice([-1, 1]) * m for m in mags]; rng.shuffle(d)
        c = tuple(gi + di for gi, di in zip(g, d))
        if min(c) < 0: continue
        cases.append((g, c, tuple(d)))
    return cases


def dist(d):
    return math.sqrt(sum(v * v for v in d))


# ------------------------------------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="*", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    parser.add_argument("--n", type=int, default=10, help="cases per stage")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pair-question", default="a1", choices=list(PAIR_QUESTIONS), help="stage 7: wording of step (a)")
    parser.add_argument("--obstacle-question", default="o1", choices=["o1", "o2", "o3"], help="stage 8: wording of step (a)")
    parser.add_argument("--obstacle-state", default="geom", choices=["geom", "blocked", "blocked_short", "blocked_free", "allowed_list"], help="stage 8: how the obstacle is worded in the state")
    parser.add_argument("--obstacle-mode", default="direct", choices=["direct", "check"],
                        help="stage 8: direct = obstacle rule inside the axis question; check = first a yes/no 'is the best direction blocked?', then the plain axis question without the blocked axis")
    parser.add_argument("--a0-wording", default="plain", choices=["plain", "exact"], help="stage 9: a0 question wording")
    parser.add_argument("--rank-context", default="with_obstacle", choices=["with_obstacle", "plain"],
                        help="stage 9: state given to steps a/b/c: with the obstacle sentence, or the plain displacement sentence only")
    parser.add_argument("--min-margin", type=int, default=2, help="stage 6 only: minimum gap (cm) between the two largest offsets; 1 = exactly 1 cm, like stage 4")
    parser.add_argument("--states", nargs="*", default=list(STATES), choices=list(STATES))
    parser.add_argument("--questions", nargs="*", default=list(QUESTIONS), choices=list(QUESTIONS))
    parser.add_argument("--labels", nargs="*", default=list(LABELS), choices=list(LABELS))
    parser.add_argument("--parts", nargs="*", default=["move", "dist"], choices=["move", "dist"])
    parser.add_argument("--no-example", action="store_true", help="skip the reference example case")
    parser.add_argument("--min-accuracy", type=float, default=80.0, help="early stop between stages (best combination, %%)")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--model", default=ask_openjev.q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_3d_distance_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line); log_file.write(line + "\n"); log_file.flush()

    log(f"OpenJev-4B (4-bit) 3-D distance tests, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    engine, load_s = ask_openjev.load_engine(args.model, args.device)
    log(f"engine loaded in {load_s:.1f} s; warm-up {1000 * ask_openjev.ask(engine, 'warm-up', 'Is this a warm-up?', None, 'noul')['model_seconds']:.0f} ms")

    results = defaultdict(list)  # key tuple -> list of (ok, p)
    latencies = []

    def ask(key, state, question, options, qtype, expected):
        t0 = time.perf_counter()
        ans = ask_openjev.ask(engine, state, question, options, qtype)
        latencies.append(time.perf_counter() - t0)
        ok = ans["selected"] == expected
        results[key].append((ok, ans["probability"]))
        top = ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:3])
        log(f"    expected={expected:<18} got={ans['selected']:<18} p={ans['probability']:.3f} {'OK' if ok else 'WRONG'}  ({top})")
        return ok

    def run_case(stage, g, c, d, tag):
        axis, sign = optimal(d)
        log(f"\n[stage {stage}] {tag} gripper={g} cube={c} offsets(cube-gripper)={d} distance={dist(d):.1f} cm "
            f"-> optimal single-axis move {AXES[axis]}{'+' if sign > 0 else '-'}"
            + (f", optimal with diagonals {optimal_label('diag', d)}" if "diag" in args.labels else ""))
        if "move" in args.parts:
            for s_key, q_key, l_key in itertools.product(args.states, args.questions, args.labels):
                options = LABELS[l_key]
                state = STATES[s_key](g, c, d, options)
                expected = optimal_label(l_key, d)
                log(f"  move  state={s_key} question={q_key} labels={l_key}")
                ask(("move", stage, s_key, q_key, l_key), state, QUESTIONS[q_key], options, "choice", expected)
        if "dist" in args.parts:
            true_d = dist(d)
            for s_key in args.states:
                state = STATES[s_key](g, c, d, LABELS["upper"])
                for factor in (0.6, 1.6):
                    t = max(1, round(factor * true_d))
                    expected = "yes" if true_d < t else "no"
                    log(f"  dist  state={s_key} T={t} cm (true {true_d:.1f})")
                    ask(("dist", stage, s_key), state, DIST_QUESTION.format(t=t), None, "noul", expected)

    step_lat = defaultdict(list)  # step -> seconds

    def timed_ask(key, state, question, options, qtype, expected, step):
        t0 = time.perf_counter()
        ok = ask(key, state, question, options, qtype, expected)
        step_lat[step].append(time.perf_counter() - t0)
        return ok

    def run_case_steps(stage, g, c, d, tag):
        best_axis, best_sign = optimal(d)
        for s_key in args.states:
            state = STATES[s_key](g, c, d, None)
            log(f"\n[stage {stage}] {tag} gripper={g} cube={c} offsets(cube-gripper)={d} -> optimal {AXES[best_axis]}{'+' if best_sign > 0 else '-'}  state={s_key}")
            log(f"  state: {state}")
            # (a) axis
            log("  step a: axis")
            t0 = time.perf_counter()
            ans = ask_openjev.ask(engine, state, STEP_QUESTIONS["axis"], AXIS_OPTIONS, "choice")
            step_lat["a axis"].append(time.perf_counter() - t0); latencies.append(step_lat["a axis"][-1])
            axis = ans["selected"]; ok_axis = axis == AXES[best_axis]
            results[("steps", stage, s_key, "a axis")].append((ok_axis, ans["probability"]))
            log(f"    expected={AXES[best_axis]:<18} got={axis:<18} p={ans['probability']:.3f} {'OK' if ok_axis else 'WRONG'}  "
                + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])) + ")")
            ai = AXES.index(axis)
            # (b) sign along the chosen axis (scored against the true sign of that axis)
            log(f"  step b: sign along {axis}")
            sign_options = {f"+{axis}": f"toward +{axis}", f"-{axis}": f"toward -{axis}"}
            exp_sign = f"{'+' if d[ai] > 0 else '-'}{axis}"
            ok_sign = timed_ask(("steps", stage, s_key, "b sign"), state, STEP_QUESTIONS["sign"].format(axis=axis), sign_options, "choice", exp_sign, "b sign")
            # (c) step size among three fixed sizes: on the chosen axis, then on the axis with the smallest offset
            small_axis = AXES[min(range(3), key=lambda k: abs(d[k]) if d[k] != 0 else 999)]
            for tag_c, ax_c in (("c step, chosen axis", axis), ("c step, smallest axis", small_axis)):
                remaining = abs(d[AXES.index(ax_c)])
                exp_no_over = f"{best_step_no_overshoot(remaining)} cm"; exp_closest = f"{best_step_closest(remaining)} cm"
                log(f"  {tag_c} = {ax_c} (remaining {remaining} cm; no-overshoot rule -> {exp_no_over}, closest rule -> {exp_closest})")
                t0 = time.perf_counter()
                ans = ask_openjev.ask(engine, state, STEP_QUESTIONS["step"].format(axis=ax_c), STEP_OPTIONS, "choice")
                step_lat[tag_c].append(time.perf_counter() - t0); latencies.append(step_lat[tag_c][-1])
                results[("steps", stage, s_key, f"{tag_c} (no overshoot)")].append((ans["selected"] == exp_no_over, ans["probability"]))
                results[("steps", stage, s_key, f"{tag_c} (closest)")].append((ans["selected"] == exp_closest, ans["probability"]))
                log(f"    expected={exp_no_over:<18} got={ans['selected']:<18} p={ans['probability']:.3f} {'OK' if ans['selected'] == exp_no_over else 'WRONG'}  "
                    + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])) + ")")
            chain_ok = ok_axis and ok_sign
            results[("steps", stage, s_key, "chain a+b = move")].append((chain_ok, float("nan")))
            step_lat["chain a+b+c"].append(step_lat["a axis"][-1] + step_lat["b sign"][-1] + step_lat["c step, chosen axis"][-1])
            # baseline: the single 6-option question
            log("  baseline: single 6-option question")
            timed_ask(("steps", stage, s_key, "baseline 6 options"), state, QUESTIONS[BASELINE_QUESTION], LABELS["short"], "choice", optimal_label("short", d), "baseline 6 options")

    def run_case_pairs(stage, g, c, d, tag):
        best = optimal_label("diag", d)                      # e.g. "-X+Z" or "+Y"
        best_axes = "".join(ch for ch in best if ch in AXES)  # "XZ" / "Y"
        for s_key in args.states:
            state = STATES[s_key](g, c, d, None)
            log(f"\n[stage {stage}] {tag} gripper={g} cube={c} offsets(cube-gripper)={d} -> optimal move {best}  state={s_key}")
            log(f"  state: {state}")
            lat = {}
            # (a) axes
            log(f"  step a: axes ({args.pair_question})")
            t0 = time.perf_counter()
            ans = ask_openjev.ask(engine, state, PAIR_QUESTIONS[args.pair_question], PAIR_OPTIONS, "choice")
            lat["a axes"] = time.perf_counter() - t0
            axes = ans["selected"]; ok_axes = axes == best_axes
            results[("pairs", stage, s_key, "a axes")].append((ok_axes, ans["probability"]))
            results[("pairs", stage, s_key, f"a axes ({'single' if len(best_axes) == 1 else 'pair'} expected)")].append((ok_axes, ans["probability"]))
            log(f"    expected={best_axes:<18} got={axes:<18} p={ans['probability']:.3f} {'OK' if ok_axes else 'WRONG'}  "
                + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:4]) + ")")
            # (b) sign per chosen axis, (c) step size per chosen axis
            signs_ok = True; lat["b signs"] = 0.0; lat["c steps"] = 0.0
            for ax in axes:
                ai = AXES.index(ax)
                if d[ai] == 0:  # the model chose an axis with nothing to move: sign/step have no ground truth
                    log(f"  step b/c skipped for {ax}: no offset on that axis"); signs_ok = False; continue
                exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                log(f"  step b: sign along {ax}")
                t0 = time.perf_counter()
                ok = ask(("pairs", stage, s_key, "b sign"), state, STEP_QUESTIONS["sign"].format(axis=ax),
                         {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice", exp_sign)
                lat["b signs"] += time.perf_counter() - t0; signs_ok &= ok
                remaining = abs(d[ai])
                exp_no_over = f"{best_step_no_overshoot(remaining)} cm"; exp_closest = f"{best_step_closest(remaining)} cm"
                log(f"  step c: step size along {ax} (remaining {remaining} cm; no-overshoot -> {exp_no_over}, closest -> {exp_closest})")
                t0 = time.perf_counter()
                ans_c = ask_openjev.ask(engine, state, STEP_QUESTIONS["step"].format(axis=ax), STEP_OPTIONS, "choice")
                lat["c steps"] += time.perf_counter() - t0
                results[("pairs", stage, s_key, "c step (no overshoot)")].append((ans_c["selected"] == exp_no_over, ans_c["probability"]))
                results[("pairs", stage, s_key, "c step (closest)")].append((ans_c["selected"] == exp_closest, ans_c["probability"]))
                log(f"    expected={exp_no_over:<18} got={ans_c['selected']:<18} p={ans_c['probability']:.3f} {'OK' if ans_c['selected'] == exp_no_over else 'WRONG'}  "
                    + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans_c["probabilities"].items(), key=lambda kv: -kv[1])) + ")")
            results[("pairs", stage, s_key, "chain a+b = move")].append((ok_axes and signs_ok, float("nan")))
            for k, v in lat.items(): step_lat[k].append(v)
            step_lat["chain a+b+c total"].append(sum(lat.values())); latencies.append(sum(lat.values()))
            step_lat["number of sub-questions"].append((1 + 2 * len(axes)) / 1000)  # stored in "seconds" for the same printer
            # baseline: the single 18-option question
            log("  baseline: single 18-option question")
            t0 = time.perf_counter()
            ok = ask(("pairs", stage, s_key, "baseline 18 options"), state, QUESTIONS["diag_two_most"], LABELS["diag"], "choice", best)
            step_lat["baseline 18 options"].append(time.perf_counter() - t0)

    def run_case_obstacle(stage, g, c, d, tag, rng):
        kind = rng.choice(["blocks best", "blocks best", "behind", "on 2nd axis"])
        obstacle = obstacle_for(d, kind, rng)
        best = optimal_label_avoiding("short", d, obstacle)        # e.g. "+Y"
        best_free = optimal_label("short", d)                        # without the obstacle
        for s_key in args.states:
            base_state = STATES[s_key](g, c, d, None).replace("the cube", "the target cube")
            state = base_state + " " + obstacle_sentence(obstacle, args.obstacle_state)
            log(f"\n[stage {stage}] {tag} gripper={g} cube={c} offsets(cube-gripper)={d} obstacle={obstacle} ({kind}) "
                f"-> best without obstacle {best_free}, best allowed {best}  state={s_key}")
            log(f"  state: {state}")
            lat = {}
            if args.obstacle_mode == "check":
                # a0: is the best free direction blocked? (yes expected only when the obstacle sits on it)
                exp_blocked = "yes" if collides(move_vector(best_free), obstacle) else "no"
                log(f"  step a0: is {best_free} blocked?")
                t0 = time.perf_counter()
                ans0 = ask_openjev.ask(engine, state, f"Would moving the gripper in the {best_free} direction hit the obstacle?", None, "noul")
                lat["a0 blocked?"] = time.perf_counter() - t0
                ok0 = ans0["selected"] == exp_blocked
                for key in ("a0 blocked?", f"a0 blocked? ({kind})"):
                    results[("obst", stage, s_key, key)].append((ok0, ans0["probability"]))
                log(f"    expected={exp_blocked:<18} got={ans0['selected']:<18} p={ans0['probability']:.3f} {'OK' if ok0 else 'WRONG'}")
                options = dict(AXIS_OPTIONS)
                if ans0["selected"] == "yes" and len(options) > 1:
                    options.pop(best_free[1])  # drop the blocked axis from the choice
                question_a = STEP_QUESTIONS["axis"].replace("the most to move", "the most to move toward the target cube")
            else:
                options, question_a = AXIS_OPTIONS, OBSTACLE_QUESTIONS[args.obstacle_question]
            log(f"  step a: axis ({'check' if args.obstacle_mode == 'check' else args.obstacle_question}, options {list(options)})")
            t0 = time.perf_counter()
            ans = ask_openjev.ask(engine, state, question_a, options, "choice")
            lat["a axis"] = time.perf_counter() - t0
            axis = ans["selected"]; ok_axis = axis == best[1]
            for key in ("a axis", f"a axis ({kind})"):
                results[("obst", stage, s_key, key)].append((ok_axis, ans["probability"]))
            log(f"    expected={best[1]:<18} got={axis:<18} p={ans['probability']:.3f} {'OK' if ok_axis else 'WRONG'}  "
                + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])) + ")")
            ai = AXES.index(axis)
            exp_sign = f"{'+' if d[ai] > 0 else '-'}{axis}"
            log(f"  step b: sign along {axis}")
            t0 = time.perf_counter()
            ok_sign = ask(("obst", stage, s_key, "b sign"), state, STEP_QUESTIONS["sign"].format(axis=axis),
                          {f"+{axis}": f"toward +{axis}", f"-{axis}": f"toward -{axis}"}, "choice", exp_sign)
            lat["b sign"] = time.perf_counter() - t0
            remaining = abs(d[ai])
            exp_no_over = f"{best_step_no_overshoot(remaining)} cm"
            log(f"  step c: step size along {axis} (remaining {remaining} cm; no-overshoot -> {exp_no_over})")
            t0 = time.perf_counter()
            ask(("obst", stage, s_key, "c step (no overshoot)"), state, STEP_QUESTIONS["step"].format(axis=axis), STEP_OPTIONS, "choice", exp_no_over)
            lat["c step"] = time.perf_counter() - t0
            move = f"{'+' if d[ai] > 0 else '-'}{axis}" if ok_sign else None
            chain_ok = ok_axis and ok_sign
            results[("obst", stage, s_key, "chain a+b = move")].append((chain_ok, float("nan")))
            results[("obst", stage, s_key, "chain hits the obstacle")].append((ok_sign and collides(move_vector(exp_sign), obstacle), float("nan")))
            for k, v in lat.items(): step_lat[k].append(v)
            step_lat["chain a+b+c total"].append(sum(lat.values())); latencies.append(sum(lat.values()))
            log("  baseline: single 6-option question with the obstacle rule")
            t0 = time.perf_counter()
            ok_b = ask(("obst", stage, s_key, "baseline 6 options"), state, OBSTACLE_BASELINE, LABELS["short"], "choice", best)
            step_lat["baseline 6 options"].append(time.perf_counter() - t0)

    def run_case_pairs_obstacle(stage, g, c, d, tag, rng):
        best_free = optimal_label("diag", d)
        blocking = rng.random() < 0.6
        if blocking:
            best_try, _ = optimal_label_excluding(d, best_free)
            if any(d[AXES.index(a)] == 0 for a in label_axes(best_try)):
                blocking = False  # blocking the only useful direction leaves a tie between useless diagonals
        if blocking:
            blocked = best_free
        else:
            others = [lab for lab in LABELS["diag"] if lab != best_free]
            blocked = rng.choice(others)
        dist_cm = rng.choice([10, 30])
        best, margin = optimal_label_excluding(d, blocked)
        if margin < 0.5:
            log(f"\n[stage {stage}] {tag} skipped: best allowed move not unique enough (margin {margin:.2f} cm)"); return
        kind = "blocks best" if blocking else "elsewhere"
        for s_key in args.states:
            plain_state = STATES[s_key](g, c, d, None).replace("the cube", "the target cube")
            state = plain_state + " " + obstacle_sentence_dir(blocked, dist_cm)
            rank_state = plain_state if args.rank_context == "plain" else state
            log(f"\n[stage {stage}] {tag} gripper={g} cube={c} offsets(cube-gripper)={d} obstacle on {blocked} at {dist_cm} cm ({kind}) "
                f"-> best without obstacle {best_free}, best allowed {best}  state={s_key}")
            log(f"  state (a0): {state}")
            if args.rank_context == "plain":
                log(f"  state (a, b, c): {rank_state}")
            lat = {}
            # a0: is the best free direction blocked?
            exp0 = "yes" if blocked == best_free else "no"
            what = (f"exactly along the {best_free} diagonal" if len(label_axes(best_free)) == 2 else f"in the {best_free} direction") \
                if args.a0_wording == "exact" else f"in the {best_free} direction"
            log(f"  step a0: is {best_free} blocked? ({args.a0_wording})")
            t0 = time.perf_counter()
            ans0 = ask_openjev.ask(engine, state, f"Would moving the gripper {what} hit the obstacle?", None, "noul")
            lat["a0 blocked?"] = time.perf_counter() - t0
            ok0 = ans0["selected"] == exp0
            for key in ("a0 blocked?", f"a0 blocked? ({kind})"):
                results[("pobs", stage, s_key, key)].append((ok0, ans0["probability"]))
            log(f"    expected={exp0:<18} got={ans0['selected']:<18} p={ans0['probability']:.3f} {'OK' if ok0 else 'WRONG'}")
            options = dict(PAIR_OPTIONS)
            if ans0["selected"] == "yes":
                options.pop(label_axes(best_free), None)
            # a: axes
            best_axes = label_axes(best)
            question_a = PAIR_QUESTIONS[args.pair_question]
            if "toward the target cube" not in question_a:
                question_a = question_a.replace("the most to move", "the most to move toward the target cube")
            log(f"  step a: axes ({args.pair_question}, options {list(options)})")
            t0 = time.perf_counter()
            ans = ask_openjev.ask(engine, rank_state, question_a, options, "choice")
            lat["a axes"] = time.perf_counter() - t0
            axes = ans["selected"]; ok_axes = axes == best_axes
            for key in ("a axes", f"a axes ({kind})"):
                results[("pobs", stage, s_key, key)].append((ok_axes, ans["probability"]))
            log(f"    expected={best_axes:<18} got={axes:<18} p={ans['probability']:.3f} {'OK' if ok_axes else 'WRONG'}  "
                + "(" + ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:4]) + ")")
            # b, c per chosen axis
            signs_ok = True; move = ""; lat["b signs"] = 0.0; lat["c steps"] = 0.0
            for ax in axes:
                ai = AXES.index(ax)
                if d[ai] == 0:
                    log(f"  step b/c skipped for {ax}: no offset on that axis"); signs_ok = False; continue
                exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                log(f"  step b: sign along {ax}")
                t0 = time.perf_counter()
                ans_b = ask_openjev.ask(engine, rank_state, STEP_QUESTIONS["sign"].format(axis=ax), {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice")
                lat["b signs"] += time.perf_counter() - t0
                okb = ans_b["selected"] == exp_sign; signs_ok &= okb; move += ans_b["selected"]
                results[("pobs", stage, s_key, "b sign")].append((okb, ans_b["probability"]))
                log(f"    expected={exp_sign:<18} got={ans_b['selected']:<18} p={ans_b['probability']:.3f} {'OK' if okb else 'WRONG'}")
                remaining = abs(d[ai]); exp_no_over = f"{best_step_no_overshoot(remaining)} cm"
                log(f"  step c: step size along {ax} (remaining {remaining} cm; no-overshoot -> {exp_no_over})")
                t0 = time.perf_counter()
                ans_c = ask_openjev.ask(engine, rank_state, STEP_QUESTIONS["step"].format(axis=ax), STEP_OPTIONS, "choice")
                lat["c steps"] += time.perf_counter() - t0
                results[("pobs", stage, s_key, "c step (no overshoot)")].append((ans_c["selected"] == exp_no_over, ans_c["probability"]))
                log(f"    expected={exp_no_over:<18} got={ans_c['selected']:<18} p={ans_c['probability']:.3f} {'OK' if ans_c['selected'] == exp_no_over else 'WRONG'}")
            # final check: if the assembled move is not the direction already checked at a0, ask whether it is blocked;
            # if so, redo step a without that axis set (one retry), then signs again
            lat["final check"] = 0.0
            if move and move != best_free:
                log(f"  final check: is {move} blocked?")
                t0 = time.perf_counter()
                ansf = ask_openjev.ask(engine, state, f"Would moving the gripper in the {move} direction hit the obstacle?", None, "noul")
                lat["final check"] += time.perf_counter() - t0
                expf = "yes" if move == blocked else "no"
                results[("pobs", stage, s_key, "final check")].append((ansf["selected"] == expf, ansf["probability"]))
                log(f"    expected={expf:<18} got={ansf['selected']:<18} p={ansf['probability']:.3f} {'OK' if ansf['selected'] == expf else 'WRONG'}")
                if ansf["selected"] == "yes" and len(options) > 1:
                    options.pop(label_axes(move), None)
                    log(f"  step a (retry): axes (options {list(options)})")
                    t0 = time.perf_counter()
                    ans = ask_openjev.ask(engine, rank_state, question_a, options, "choice")
                    axes = ans["selected"]; ok_axes = axes == best_axes
                    log(f"    expected={best_axes:<18} got={axes:<18} p={ans['probability']:.3f} {'OK' if ok_axes else 'WRONG'}")
                    signs_ok = True; move = ""
                    for ax in axes:
                        ai = AXES.index(ax)
                        if d[ai] == 0: signs_ok = False; continue
                        exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                        ans_b = ask_openjev.ask(engine, rank_state, STEP_QUESTIONS["sign"].format(axis=ax), {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice")
                        signs_ok &= ans_b["selected"] == exp_sign; move += ans_b["selected"]
                    lat["final check"] += time.perf_counter() - t0
                    results[("pobs", stage, s_key, "a axes after retry")].append((ok_axes, ans["probability"]))
            results[("pobs", stage, s_key, "chain = best allowed move")].append((ok_axes and signs_ok, float("nan")))
            results[("pobs", stage, s_key, "chain hits the obstacle")].append((move == blocked, float("nan")))
            for k, v in lat.items(): step_lat[k].append(v)
            step_lat["chain total"].append(sum(lat.values())); latencies.append(sum(lat.values()))
            step_lat["number of sub-questions"].append((2 + 2 * len(axes)) / 1000)
            log("  baseline: single 18-option question with the obstacle rule")
            t0 = time.perf_counter()
            ask(("pobs", stage, s_key, "baseline 18 options"), state,
                "Each move shifts the gripper by 5 cm along each axis it names, at once, and must not hit the obstacle. "
                "Select the move that covers the directions where the gripper has the most to move toward the target cube.",
                LABELS["diag"], "choice", best)
            step_lat["baseline 18 options"].append(time.perf_counter() - t0)

    if not args.no_example:
        log("\n" + "=" * 100 + "\nreference example\n" + "=" * 100)
        g, c = EXAMPLE
        run_case(3, g, c, tuple(ci - gi for gi, ci in zip(g, c)), "reference example")

    def acc(rows):
        return 100 * sum(ok for ok, _ in rows) / len(rows)

    for stage in args.stages:
        log("\n" + "=" * 100 + f"\nstage {stage}: {args.n} cases\n" + "=" * 100)
        for i, (g, c, d) in enumerate(make_cases(stage, args.n, args.seed, args.min_margin)):
            if stage == 6:
                run_case_steps(stage, g, c, d, f"case {i + 1}/{args.n}")
            elif stage == 7:
                run_case_pairs(stage, g, c, d, f"case {i + 1}/{args.n}")
            elif stage == 8:
                run_case_obstacle(stage, g, c, d, f"case {i + 1}/{args.n}", random.Random(args.seed * 1000 + i))
            elif stage == 9:
                run_case_pairs_obstacle(stage, g, c, d, f"case {i + 1}/{args.n}", random.Random(args.seed * 1000 + i))
            else:
                run_case(stage, g, c, d, f"case {i + 1}/{args.n}")
        if stage in (6, 7, 8, 9):
            log(f"\n--- stage {stage} summary (chain vs single question) ---")
            for k, rows in sorted(results.items()):
                if k[0] not in ("steps", "pairs", "obst", "pobs"): continue
                ps = [p for _, p in rows if p == p]
                log(f"  state={k[2]:<22} {k[3]:<20} n={len(rows):>3} accuracy={acc(rows):6.1f}%" + (f" mean p={statistics.mean(ps):.3f}" if ps else ""))
            log("  latency per step (end to end):")
            for step, lat in step_lat.items():
                ms = [1000 * x for x in lat]
                unit = "" if step.startswith("number") else " ms"
                log(f"    {step:<26} n={len(ms):>3} mean={statistics.mean(ms):6.1f}{unit} median={statistics.median(ms):6.1f}{unit}")
            continue
        # stage summary: per combination, then marginals
        log(f"\n--- stage {stage} summary (move part) ---")
        combos = {k: v for k, v in results.items() if k[0] == "move" and k[1] == stage}
        best = 0.0
        for k, rows in sorted(combos.items(), key=lambda kv: -acc(kv[1])):
            best = max(best, acc(rows))
            log(f"  state={k[2]:<15} question={k[3]:<8} labels={k[4]:<6} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
        for pos, name in ((2, "state"), (3, "question"), (4, "labels")):
            marg = defaultdict(list)
            for k, rows in combos.items(): marg[k[pos]].extend(rows)
            log(f"  by {name}: " + ", ".join(f"{m}={acc(r):.0f}%" for m, r in sorted(marg.items(), key=lambda kv: -acc(kv[1]))))
        dist_rows = {k: v for k, v in results.items() if k[0] == "dist" and k[1] == stage}
        if dist_rows:
            log(f"--- stage {stage} summary (dist part, noul 'less than T cm') ---")
            for k, rows in sorted(dist_rows.items(), key=lambda kv: -acc(kv[1])):
                log(f"  state={k[2]:<15} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
        if combos and not args.no_early_stop and best < args.min_accuracy and stage != args.stages[-1]:
            log(f"\n>>> early stop: best combination of stage {stage} is {best:.1f}% < {args.min_accuracy:.0f}%; "
                f"fix the wording before the harder stages (--no-early-stop to force)")
            break

    ms = sorted(1000 * x for x in latencies)
    log(f"\nlatency: n={len(ms)} mean={statistics.mean(ms):.0f} ms median={statistics.median(ms):.0f} ms "
        f"p95={ms[min(len(ms) - 1, int(0.95 * len(ms)))]:.0f} ms")
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
