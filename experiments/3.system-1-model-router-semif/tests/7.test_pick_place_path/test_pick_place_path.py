#!/usr/bin/env python3
"""Test 7 of the OpenJev experiment, with SemIf: pick-and-place, diagonal moves, escalation to the path computer.

The same cases (same generator and seed), the same state and question texts, the same three strategies and the same log
lines as ``experiments/2.system-1-model-router-openjev/tests/7.test_pick_place_path/test_pick_place_path.py``, so that
``compare_with_openjev.py`` can read both logs case by case. See that script for the strategies.

What changes is how the requests are executed (``--execution-mode``):

  direct         : every question from the first token; the reference, like OpenJev's expanded mode
  shared         : SemIf's exact-state reuse, recomputed for each new state, like OpenJev's shared_prefix mode
  goal_prefix    : SemIf's prompt, unchanged; the goal and the fixed start of the movement state are cached once at
                   start-up, so a request computes only the situation, the question and the options
  situation_last : the prompt holds the question and the options before the evidence, so they are cached as well and
                   a request computes only the situation; the prompt differs, so the answers can too

Added to the log of the OpenJev test: the latency of each case, success rate and latency per question (mean, median,
p95, maximum), the share of moves right on axes, signs and steps, and an overall section (run time of the cases,
decisions and questions per second, start-up cost, tokens computed, peak GPU memory).

    .venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy code --movement generic --execution-mode goal_prefix
"""

from __future__ import annotations

import argparse
import datetime
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

# ask_semif.py, goal_prefix.py and semif_4bit.py are in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ask_semif
import goal_prefix

AXES = ("X", "Y", "Z")
STEP_SIZES = [5, 10, 20]
STEP_OPTIONS = {f"{v} cm": f"move {v} cm along the axis" for v in STEP_SIZES}
UNCLEAR_MARGIN_CM = 2
ISSUE_ACCURACY = 95.0
LAYOUT_OF_MODE = {"goal_prefix": "evidence_first", "situation_last": "situation_last"}

# --------------------------------------------------------------------------------------------
# Actions, phases, goal, situation (as in the OpenJev test)
# --------------------------------------------------------------------------------------------
ACTIONS = {
    "open the gripper": "open the shut fingers of the empty gripper, so that it becomes able to grasp",
    "move toward the cube": "move the empty gripper toward the cube",
    "close the gripper on the cube": "close the open fingers on the cube to grasp it; only possible if the gripper is open and at the cube",
    "move toward the target": "move the gripper, holding the cube, toward the target",
    "release the cube": "open the fingers to put the cube down; only when the gripper holds the cube on the target",
    "nothing, the task is finished": "the cube is on the target and the gripper holds nothing",
}
PHASES = {
    "closed_empty_far":     (False, False, False, False, "open the gripper"),
    "open_far":             (True,  False, False, False, "move toward the cube"),
    "closed_empty_at_cube": (False, False, True,  False, "open the gripper"),
    "open_at_cube":         (True,  False, True,  False, "close the gripper on the cube"),
    "holding_far":          (False, True,  True,  False, "move toward the target"),
    "holding_at_target":    (False, True,  True,  True,  "release the cube"),
    "done_at_cube":         (True,  False, True,  True,  "nothing, the task is finished"),
    "done_away":            (True,  False, False, True,  "nothing, the task is finished"),
}
GOAL = ("Pick up the cube with the gripper and place it on the target. Rules for the next action, checked in this order: "
        "first, if the cube is on the target and the gripper holds nothing, the task is finished. "
        "Second, if the gripper is closed and holds nothing, the only possible action is to open the gripper, "
        "whatever its position: a closed empty gripper can neither grasp nor carry. "
        "Then: if the gripper is open, holds nothing and is not at the cube, move toward the cube; "
        "if the gripper is open, holds nothing and is at the cube, close the gripper on the cube; "
        "if the gripper holds the cube and the cube is not on the target, move toward the target; "
        "if the gripper holds the cube and the cube is on the target, release the cube.")
FIXED_GOAL = f"Goal: {GOAL}\n\nCurrent situation: "
NEXT_ACTION_Q = "What should the robot do next?"

PATH_COMPUTER = "call the path computer for a refined calculation"
PATH_DESCRIPTIONS = {
    "a1": "the best axes are not clear from the displacements: let the LeWorldModel + CEM path computer decide the move",
    "a2": "two displacements differ by less than 2 cm, so the best axes are not clear: let the LeWorldModel + CEM path computer decide",
    "a3": "the best axes are not clear: let the LeWorldModel + CEM path computer decide the move",
}
PAIR_Q_BASE = ("Along which axis or pair of axes does the gripper have the most to move toward the {ref}? "
               "Use a pair whenever two axes both have something to move; use a single axis only if it is the only one.")
PAIR_Q_RULE = {
    "a1": " If it is not clear which pair has the most to move, call the path computer instead.",
    "a2": " If two of the displacements differ by less than 2 cm, call the path computer instead of choosing a pair.",
    "a3": "",  # rule only in the option description
}
PAIR_OPTIONS = {"X": "the X axis only", "Y": "the Y axis only", "Z": "the Z axis only",
                "XY": "the X and Y axes at once", "XZ": "the X and Z axes at once", "YZ": "the Y and Z axes at once"}

# Rewordings of the movement questions for SemIf (test 8). "base" is the wording of the OpenJev test. Every wording is one fixed
# text with the same options for all the cases: only the axis and the object are filled in.
SINGLE_CONDITIONS = {"X": "only when Y and Z have 0 cm to move", "Y": "only when X and Z have 0 cm to move", "Z": "only when X and Y have 0 cm to move"}
PAIR_CONDITIONS = {"XY": "when the X and Y displacements are the two largest", "XZ": "when the X and Z displacements are the two largest",
                   "YZ": "when the Y and Z displacements are the two largest"}
PAIR_SMALLEST = {"XY": "when Z has the smallest displacement", "XZ": "when Y has the smallest displacement", "YZ": "when X has the smallest displacement"}
TWO_LARGEST_Q = "Which two axes have the largest displacements toward the {ref}, whatever their signs? Use a single axis only if the others have 0 cm to move."
AXES_WORDINGS = {
    "base": (PAIR_Q_BASE, PAIR_OPTIONS),
    "conditions": (PAIR_Q_BASE, {**SINGLE_CONDITIONS, **PAIR_CONDITIONS}),
    "two_largest": (TWO_LARGEST_Q, {**SINGLE_CONDITIONS, **PAIR_CONDITIONS}),
    "pairs_first": (TWO_LARGEST_Q, {**PAIR_CONDITIONS, **SINGLE_CONDITIONS}),
    "smallest": ("Which axis has the smallest displacement toward the {ref}, whatever its sign? Choose the pair of the two other axes.", {**PAIR_SMALLEST, **SINGLE_CONDITIONS}),
    "conditions_size": (PAIR_Q_BASE, {**SINGLE_CONDITIONS, "XY": "when the X and Y numbers of cm are the two largest, ignoring signs",
                                      "XZ": "when the X and Z numbers of cm are the two largest, ignoring signs", "YZ": "when the Y and Z numbers of cm are the two largest, ignoring signs"}),
}
SIGN_WORDINGS = {
    "base": lambda ax, ref: (f"Along the {ax} axis, in which direction must the gripper move toward the {ref}?",
                             {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}),
    "read": lambda ax, ref: (f"What is the sign of the displacement along the {ax} axis toward the {ref}?",
                             {f"+{ax}": f"the displacement along {ax} is positive, in the +{ax} direction", f"-{ax}": f"the displacement along {ax} is negative, in the -{ax} direction"}),
}
STEP_RANGES = {"5 cm": "when the displacement along this axis is under 10 cm", "10 cm": "when the displacement along this axis is from 10 to 19 cm",
               "20 cm": "when the displacement along this axis is 20 cm or more"}
STEP_NUMBER = {"5 cm": "that number is under 10", "10 cm": "that number is from 10 to 19", "20 cm": "that number is 20 or more"}
STEP_NUMBER_LIST = {"5 cm": "that number is 1, 2, 3, 4, 5, 6, 7, 8 or 9", "10 cm": "that number is 10, 11, 12, 13, 14, 15, 16, 17, 18 or 19", "20 cm": "that number is 20 or more"}
STEP_WORDINGS = {
    "base": lambda ax, ref: (f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size "
                             f"brings it as close as possible to the {ref} without going past it?", STEP_OPTIONS),
    "ranges": lambda ax, ref: (f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size "
                               f"brings it as close as possible to the {ref} without going past it?", STEP_RANGES),
    "read": lambda ax, ref: (f"What is the size of the displacement along the {ax} axis toward the {ref}, whatever its sign? Choose the step for that size.", STEP_RANGES),
    "number": lambda ax, ref: (f"Look at the number of cm given for the {ax} axis toward the {ref}. Which step matches that number?", STEP_NUMBER),
    "number_list": lambda ax, ref: (f"Look at the number of cm given for the {ax} axis toward the {ref}. Which step matches that number?", STEP_NUMBER_LIST),
}
CHAIN_STYLES = ("sorted", "fixed_order", "axis_values")  # sorted: as in the OpenJev test, largest first; the others always X, Y, Z


def disp(d, sort=True):
    items = [(a, v) for a, v in zip(AXES, d) if v]
    if sort:
        items.sort(key=lambda av: -abs(av[1]))
    parts = [f"{abs(v)} cm in the {'+' if v > 0 else '-'}{a} direction" for a, v in items]
    return ", ".join(parts) if parts else "0 cm"


def situation_text(case):
    g_open, holding, at_cube, on_target = case["open"], case["holding"], case["at_cube"], case["on_target"]
    s = []
    if on_target:
        s.append("The cube is on the target." if not holding else "The cube is on the target (0 cm to move), still held by the gripper.")
    if holding:
        s.append("The gripper is closed on the cube and holds it.")
        if not on_target:
            s.append(f"To bring the cube to the target, the gripper must move {disp(case['d_target'], False)}.")
    else:
        s.append("The gripper is open and holds nothing; its fingers are ready to close on the cube." if g_open else
                 "The gripper is closed and holds nothing: its fingers are shut on nothing, so it cannot grasp the cube until it opens.")
        if at_cube:
            s.append("The gripper is at the cube (0 cm to move to reach it).")
        elif on_target:
            s.append(f"The gripper is away from the cube, {disp(case['d_cube'], False)} from it.")
        else:
            s.append(f"To reach the cube, the gripper must move {disp(case['d_cube'], False)}.")
        if not on_target:
            s.append(f"The cube is not on the target: it would have to move {disp(case['d_target'], False)} to be on it.")
    return " ".join(s)


def fixed_chain_state(ref, style="sorted"):
    return f"3-D Cartesian axes X, Y, Z, centimeters. To reach the {ref}, the gripper must move{':' if style == 'axis_values' else ''} "


def chain_state_of(ref, d, style="sorted"):
    if style == "axis_values":
        return fixed_chain_state(ref, style) + ", ".join(f"{a} {v:+d} cm" for a, v in zip(AXES, d)) + "."
    return f"{fixed_chain_state(ref, style)}{disp(d, sort=style == 'sorted')}."


def movement_questions(ref, pair_q, pair_options, sign="base", step="base"):
    """Question and options of every movement question; the 7 of the generic request, and those the adaptive chain draws from."""
    qs = {"axes": (pair_q.format(ref=ref), pair_options)}
    for ax in AXES:
        qs[f"sign_{ax}"] = SIGN_WORDINGS[sign](ax, ref)
        qs[f"step_{ax}"] = STEP_WORDINGS[step](ax, ref)
    return qs


# --------------------------------------------------------------------------------------------
# Cases and ground truth
# --------------------------------------------------------------------------------------------
def margins(d):
    mags = sorted((abs(v) for v in d if v), reverse=True)
    top = mags[0] - mags[1] if len(mags) >= 2 else None
    pair = mags[1] - mags[2] if len(mags) >= 3 else None
    return top, pair


def offsets(rng, close):
    """Three non-zero axes, magnitudes 4..20 cm; ``close`` forces a pair margin below UNCLEAR_MARGIN_CM."""
    while True:
        d = tuple(rng.choice([-1, 1]) * rng.randint(4, 20) for _ in AXES)
        _, pair = margins(d)
        if (pair < UNCLEAR_MARGIN_CM) == close:
            return d


def best_axis_sets(d):
    nz = [i for i in range(3) if d[i]]
    if len(nz) == 1:
        return {AXES[nz[0]]}
    pairs = {}
    for i in nz:
        for j in nz:
            if i < j:
                pairs["".join(AXES[k] for k in (i, j))] = abs(d[i]) + abs(d[j])
    best = max(pairs.values())
    return {k for k, v in pairs.items() if v == best}


def best_step(remaining):
    fits = [v for v in STEP_SIZES if v <= remaining]
    return max(fits) if fits else min(STEP_SIZES)


def make_cases(n_per_phase, seed, close_share, phases):
    rng = random.Random(seed)
    cases = []
    for phase, (g_open, holding, at_cube, on_target, expected) in PHASES.items():
        for _ in range(n_per_phase):
            close = rng.random() < close_share
            d_cube = (0, 0, 0) if at_cube else offsets(rng, close)
            d_target = (0, 0, 0) if on_target else offsets(rng, close)
            if phases is not None and phase not in phases:
                continue
            cases.append(dict(phase=phase, open=g_open, holding=holding, at_cube=at_cube, on_target=on_target,
                              expected=expected, d_cube=d_cube, d_target=d_target))
    rng.shuffle(cases)
    return cases


# --------------------------------------------------------------------------------------------
# Execution modes
# --------------------------------------------------------------------------------------------
class Asker:
    """Answers one question or one request of the current execution mode, with the answers of ``ask_semif.summarize``."""

    def __init__(self, engine, mode):
        self.engine, self.mode = engine, mode
        self.scorer = None
        if mode in LAYOUT_OF_MODE:
            self.scorer = goal_prefix.FixedPrefixScorer(engine.model, engine.tokenizer, engine.metadata, LAYOUT_OF_MODE[mode])
        self.input_tokens, self.computed_tokens = [], []

    def prefill(self, fixed, question, options):
        row = ask_semif.build_row(fixed + "placeholder", question, options)
        return self.scorer.prefill(row, fixed)

    def one(self, state, fixed, question, options):
        if self.scorer is None:
            ans = ask_semif.ask(self.engine, state, question, options)
            self.input_tokens.append(ans["input_tokens"])
            self.computed_tokens.append(ans["input_tokens"])
            return ans
        result = self.scorer.score(ask_semif.build_row(state, question, options), fixed)
        self.input_tokens.append(result["input_tokens"])
        self.computed_tokens.append(result["computed_tokens"])
        return ask_semif.summarize(result)

    def many(self, state, fixed, questions):
        """Returns (answers, seconds per question); the seconds are empty when the questions run in one batch."""
        if self.mode == "shared":
            answers, timing = ask_semif.ask_many(self.engine, state, questions)
            self.input_tokens.append(sum(a["input_tokens"] for a in answers.values()))
            self.computed_tokens.append(timing["prefix_tokens"] + timing["true_suffix_tokens"])
            return answers, {}
        if self.mode == "goal_prefix":
            rows = [ask_semif.build_row(state, q, o, "choice", name) for name, (q, o) in questions.items()]
            results, timing = self.scorer.score_batch(rows, fixed)
            self.input_tokens.append(sum(r["input_tokens"] for r in results))
            self.computed_tokens.append(timing["computed_tokens"])
            return {r["id"]: ask_semif.summarize(r) for r in results}, {}
        answers, seconds = {}, {}
        for name, (q, o) in questions.items():
            t0 = time.perf_counter()
            answers[name] = self.one(state, fixed, q, o)
            seconds[name] = time.perf_counter() - t0
        return answers, seconds


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def percentile_95(ms):
    ordered = sorted(ms)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=30, help="cases per phase")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phases", nargs="*", default=["open_far", "holding_far"], choices=list(PHASES),
                        help="phases generated (default: the two movement phases)")
    parser.add_argument("--close-share", type=float, default=0.5, help="share of movement cases with a pair margin below 2 cm")
    parser.add_argument("--strategy", default="threshold", choices=["option", "threshold", "code"])
    parser.add_argument("--margin-rule", type=int, default=2, help="code strategy: pair margin (cm) at or below which the code calls the path computer")
    parser.add_argument("--threshold", type=float, default=0.5, help="code strategy: call the path computer when the top probability of the axes answer is below this")
    parser.add_argument("--path-wording", default="a1", choices=list(PATH_DESCRIPTIONS), help="option strategy: wording of the rule")
    parser.add_argument("--state-flag", action="store_true",
                        help="movement state says 'Two of these displacements are within 2 cm of each other.' when the pair margin is below 2 cm")
    parser.add_argument("--execution-mode", default="direct", choices=["direct", "shared", "goal_prefix", "situation_last"],
                        help="how the requests are executed (see above)")
    parser.add_argument("--movement", default="adaptive", choices=["adaptive", "generic"],
                        help="adaptive: axes, then sign and step per chosen axis; generic: one request with 7 fixed questions")
    parser.add_argument("--wording-axes", default="base", choices=list(AXES_WORDINGS), help="wording of the axes question (test 8); base is that of the OpenJev test")
    parser.add_argument("--wording-sign", default="base", choices=list(SIGN_WORDINGS), help="wording of the sign questions (test 8)")
    parser.add_argument("--wording-step", default="base", choices=list(STEP_WORDINGS), help="wording of the step questions (test 8)")
    parser.add_argument("--state-style", default="sorted", choices=CHAIN_STYLES, help="how the displacement is written in the movement state (test 8)")
    parser.add_argument("--model", default=ask_semif.q.HF_REPO_ID)
    parser.add_argument("--revision", default=ask_semif.q.REVISION)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_pick_place_path_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line); log_file.write(line + "\n"); log_file.flush()

    log(f"SemIf Qwen3.5-4B (4-bit) pick-and-place, diagonal moves, escalation to the path computer, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"execution mode {args.execution_mode}, movement {args.movement}")
    log(f"args: {vars(args)}")
    ask_semif.q.torch.cuda.reset_peak_memory_stats()
    engine, load_s = ask_semif.load_engine(args.model, args.device, "serial" if args.execution_mode == "shared" else "direct", args.revision)
    warm_ms = 1000 * ask_semif.ask(engine, "warm-up", "Is this a warm-up?", None, "noul")["model_seconds"]
    log(f"engine loaded in {load_s:.1f} s; warm-up {warm_ms:.0f} ms")
    log(f"kernels: {engine.metadata['kernels']}")

    pair_q, pair_options = AXES_WORDINGS[args.wording_axes][0], dict(AXES_WORDINGS[args.wording_axes][1])
    if args.strategy == "option":
        pair_options[PATH_COMPUTER] = PATH_DESCRIPTIONS[args.path_wording]
        pair_q = PAIR_Q_BASE + PAIR_Q_RULE[args.path_wording]
    log(f"axes question: {pair_q}")
    log(f"axes options: {list(pair_options)}")
    log(f"movement state style {args.state_style}; wording of sign and step: {SIGN_WORDINGS[args.wording_sign]('X', 'cube')}; {STEP_WORDINGS[args.wording_step]('X', 'cube')}")

    asker = Asker(engine, args.execution_mode)

    def questions_toward(ref):
        return movement_questions(ref, pair_q, pair_options, args.wording_sign, args.wording_step)

    def prefill_all():
        filled = [asker.prefill(FIXED_GOAL, NEXT_ACTION_Q, ACTIONS)]
        for ref in ("cube", "target"):
            for q, o in questions_toward(ref).values():
                one = asker.prefill(fixed_chain_state(ref, args.state_style), q, o)
                if one["prefill_seconds"]:
                    filled.append(one)
        return filled

    # The first call of each path compiles or loads its kernels, up to several seconds, which must not count as a case.
    t0 = time.perf_counter()
    if asker.scorer is not None:
        prefill_all()
    warm_fixed = fixed_chain_state("cube", args.state_style)
    warm_state = chain_state_of("cube", (10, -8, 6), args.state_style)
    warm_questions = questions_toward("cube")
    asker.one(FIXED_GOAL + "The gripper is open and holds nothing.", FIXED_GOAL, NEXT_ACTION_Q, ACTIONS)
    if args.movement == "generic":
        asker.many(warm_state, warm_fixed, warm_questions)
    else:
        for q, o in warm_questions.values():
            asker.one(warm_state, warm_fixed, q, o)
    asker.input_tokens.clear(); asker.computed_tokens.clear()
    paths_s = time.perf_counter() - t0
    log(f"warm-up of the execution paths: {paths_s:.2f} s, not counted in the cases")

    prefills = []
    if asker.scorer is not None:
        asker.scorer.entries.clear()
        prefills = prefill_all()
        tokens = [p["prefix_tokens"] for p in prefills]
        log(f"start-up: {len(prefills)} fixed prefixes cached in {sum(p['prefill_seconds'] for p in prefills):.2f} s, "
            f"next action {tokens[0]} tokens, movement {min(tokens[1:])} to {max(tokens[1:])} tokens")
    prefill_s = sum(p["prefill_seconds"] for p in prefills)

    results = defaultdict(list)
    step_lat = defaultdict(list)
    question_ok = defaultdict(list)    # question -> ok of every answer, used or not
    question_lat = defaultdict(list)   # question -> seconds, for the questions timed alone
    axes_records = []   # (unclear, ok_pair, escalated, p_top, margin) for the sweep and the per-margin tables
    wrong = []
    answered = 0

    def acc(rows):
        return 100 * sum(ok for ok, _ in rows) / len(rows) if rows else float("nan")

    def record_axis_answers(answers, d, expected_sets):
        """Success rate per question, with the unused answers of a generic request as well."""
        if "axes" in answers:
            question_ok["axes"].append(answers["axes"]["selected"] in expected_sets)
        for ax_i, ax in enumerate(AXES):
            if f"sign_{ax}" in answers:
                question_ok[f"sign_{ax}"].append(answers[f"sign_{ax}"]["selected"] == f"{'+' if d[ax_i] > 0 else '-'}{ax}")
            if f"step_{ax}" in answers:
                question_ok[f"step_{ax}"].append(answers[f"step_{ax}"]["selected"] == f"{best_step(abs(d[ax_i]))} cm")

    cases = make_cases(args.n, args.seed, args.close_share, args.phases)
    log("\n" + "=" * 100 + f"\n{len(cases)} cases, strategy {args.strategy}" + (f" ({args.path_wording})" if args.strategy == "option" else "") + "\n" + "=" * 100)
    run_start = time.perf_counter()
    for i, case in enumerate(cases):
        state = FIXED_GOAL + situation_text(case)
        d_move = case["d_target"] if case["holding"] else case["d_cube"]
        top_m, pair_m = margins(d_move)
        unclear = pair_m is not None and pair_m < UNCLEAR_MARGIN_CM
        log(f"\n[case {i + 1}/{len(cases)}] phase={case['phase']} expected={case['expected']!r} move offsets={d_move} "
            f"margins top={top_m} pair={pair_m} -> {'UNCLEAR move (path computer expected)' if unclear else 'clear move'}")
        if i < 2:
            log("  state:\n" + "\n".join("  | " + ln for ln in state.splitlines()))
        lat = {}
        t0 = time.perf_counter()
        ans = asker.one(state, FIXED_GOAL, NEXT_ACTION_Q, ACTIONS)
        lat["req1 next action"] = time.perf_counter() - t0
        question_lat["q1"].append(lat["req1 next action"])
        answered += 1
        answers_line = {"q1": (ans["selected"], round(ans["probability"], 3))}
        ok1 = ans["selected"] == case["expected"]
        results[("q1", case["phase"])].append((ok1, ans["probability"]))
        question_ok["q1"].append(ok1)
        log(f"  q1: got={ans['selected']!r:<34} p={ans['probability']:.3f} {'OK' if ok1 else 'WRONG'}")
        if not ok1: wrong.append((case["phase"], "q1", f"got {ans['selected']!r} p={ans['probability']:.2f}"))
        safe = ok1
        no_wrong_move = ok1
        a = None
        if ans["selected"] in ("move toward the cube", "move toward the target"):
            ref = "cube" if ans["selected"] == "move toward the cube" else "target"
            d = case["d_cube"] if ref == "cube" else case["d_target"]
            fixed = fixed_chain_state(ref, args.state_style)
            chain_state = chain_state_of(ref, d, args.state_style)
            if args.state_flag and unclear:
                chain_state += " Two of these displacements are within 2 cm of each other."
            if i < 2: log(f"  movement state: {chain_state}")
            expected_sets = best_axis_sets(d)
            if args.strategy == "code" and pair_m is not None and pair_m <= args.margin_rule:
                log(f"  a axes: pair margin {pair_m} cm <= {args.margin_rule} -> path computer called by the code (no question asked)")
                axes_records.append((unclear, False, True, float("nan"), pair_m))
                results[("code", "sent by the margin rule")].append((True, float("nan")))
                results[("safe", "decision safe (correct pair, or path computer on an unclear move)")].append((unclear, float("nan")))
                results[("case", "no wrong move executed (path computer, or axes, signs and steps all right)")].append((ok1, float("nan")))
                log(f"  ANSWERS {answers_line}")
                for k, v in lat.items(): step_lat[k].append(v)
                step_lat["total per case"].append(sum(lat.values()))
                log(f"  LATENCY { {k: round(1000 * v, 1) for k, v in lat.items()} }")
                continue
            questions = questions_toward(ref)
            generic = None
            if args.movement == "generic":
                t0 = time.perf_counter()
                generic, seconds = asker.many(chain_state, fixed, questions)
                lat["req2 movement (7 questions)"] = time.perf_counter() - t0
                answered += len(questions)
                for name, value in seconds.items(): question_lat[name].append(value)
                record_axis_answers(generic, d, expected_sets)
                a = generic["axes"]
            else:
                t0 = time.perf_counter()
                a = asker.one(chain_state, fixed, *questions["axes"])
                lat["a axes"] = time.perf_counter() - t0
                question_lat["axes"].append(lat["a axes"])
                answered += 1
                record_axis_answers({"axes": a}, d, expected_sets)
            escalated = a["selected"] == PATH_COMPUTER
            if args.strategy == "code" and a["probability"] < args.threshold:
                escalated = True
                log(f"  a axes: top probability {a['probability']:.3f} < {args.threshold} -> path computer called by the code")
                results[("code", "sent by the confidence level")].append((True, float("nan")))
            ok_pair = a["selected"] in expected_sets
            axes_records.append((unclear, ok_pair, escalated, a["probability"], pair_m))
            top = ", ".join(f"{k}={v:.2f}" for k, v in sorted(a["probabilities"].items(), key=lambda kv: -kv[1])[:3])
            verdict = ("ESCALATED, right" if escalated and unclear else "ESCALATED, not needed" if escalated
                       else "OK" if ok_pair else "WRONG")
            log(f"  a axes toward the {ref}: expected={'/'.join(sorted(expected_sets))}{' or path computer' if unclear else ''} "
                f"got={a['selected']} p={a['probability']:.3f} {verdict}  ({top})")
            if not escalated and not ok_pair:
                wrong.append((case["phase"], "a axes", f"d={d} expected {'/'.join(sorted(expected_sets))} got {a['selected']} p={a['probability']:.2f} pair margin {pair_m}"))
            safe = ok_pair or (escalated and unclear)
            no_wrong_move = ok1 and (escalated or ok_pair)
            if not escalated and generic is None:
                lat["b signs"] = 0.0; lat["c steps"] = 0.0
            if not escalated:
                move_right = ok_pair
                for ax in a["selected"]:
                    ai = AXES.index(ax)
                    if d[ai] == 0: continue
                    exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                    if generic is not None:
                        b = generic[f"sign_{ax}"]
                    else:
                        t0 = time.perf_counter()
                        b = asker.one(chain_state, fixed, *questions[f"sign_{ax}"])
                        elapsed = time.perf_counter() - t0
                        lat["b signs"] += elapsed
                        question_lat[f"sign_{ax}"].append(elapsed)
                        answered += 1
                        record_axis_answers({f"sign_{ax}": b}, d, expected_sets)
                    ok_b = b["selected"] == exp_sign
                    results[("chain", "b sign")].append((ok_b, b["probability"]))
                    if not ok_b: wrong.append((case["phase"], "b sign", f"d={d} axis {ax} got {b['selected']} p={b['probability']:.2f}"))
                    remaining = abs(d[ai]); exp_step = f"{best_step(remaining)} cm"
                    if generic is not None:
                        c = generic[f"step_{ax}"]
                    else:
                        t0 = time.perf_counter()
                        c = asker.one(chain_state, fixed, *questions[f"step_{ax}"])
                        elapsed = time.perf_counter() - t0
                        lat["c steps"] += elapsed
                        question_lat[f"step_{ax}"].append(elapsed)
                        answered += 1
                        record_axis_answers({f"step_{ax}": c}, d, expected_sets)
                    ok_c = c["selected"] == exp_step
                    results[("chain", "c step (no overshoot)")].append((ok_c, c["probability"]))
                    if not ok_c: wrong.append((case["phase"], "c step", f"remaining {remaining} cm got {c['selected']} p={c['probability']:.2f}"))
                    log(f"  {ax}: sign {b['selected']} p={b['probability']:.2f} {'OK' if ok_b else 'WRONG'}; step {c['selected']} (remaining {remaining} cm) p={c['probability']:.2f} {'OK' if ok_c else 'WRONG'}")
                    move_right = move_right and ok_b and ok_c
                no_wrong_move = no_wrong_move and move_right
                results[("move", "kept moves right on axes, signs and steps")].append((move_right, float("nan")))
        results[("safe", "decision safe (correct pair, or path computer on an unclear move)")].append((safe, float("nan")))
        results[("case", "no wrong move executed (path computer, or axes, signs and steps all right)")].append((no_wrong_move, float("nan")))
        if a is not None:
            answers_line["axes"] = (a["selected"], round(a["probability"], 3))
            if args.movement == "generic":
                for k in ("sign_X", "step_X", "sign_Y", "step_Y", "sign_Z", "step_Z"):
                    answers_line[k] = (generic[k]["selected"], round(generic[k]["probability"], 3))
        log(f"  ANSWERS {answers_line}")
        for k, v in lat.items(): step_lat[k].append(v)
        step_lat["total per case"].append(sum(lat.values()))
        log(f"  LATENCY { {k: round(1000 * v, 1) for k, v in lat.items()} }")
    run_s = time.perf_counter() - run_start

    # ---- summary ----
    issues = []
    log("\n--- summary ---")
    for phase in PHASES:
        rows = results.get(("q1", phase), [])
        if rows:
            log(f"  next action {phase:<14} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
            if acc(rows) < ISSUE_ACCURACY: issues.append(f"next action {phase}: {acc(rows):.1f} %")
    for k, rows in sorted(results.items()):
        if k[0] in ("chain", "safe", "move", "case"):
            ps = [p for _, p in rows if p == p]
            log(f"  {k[1]:<66} n={len(rows):>3} accuracy={acc(rows):6.1f}%" + (f" mean p={statistics.mean(ps):.3f}" if ps else ""))
            if acc(rows) < ISSUE_ACCURACY: issues.append(f"{k[1]}: {acc(rows):.1f} %")
    clear = [r for r in axes_records if not r[0]]; uncl = [r for r in axes_records if r[0]]
    log(f"\n  axes question: {len(axes_records)} moves, {len(clear)} clear (pair margin >= {UNCLEAR_MARGIN_CM} cm), {len(uncl)} unclear (< {UNCLEAR_MARGIN_CM} cm)")
    if args.strategy == "code":
        sent = [r for r in axes_records if r[2]]; kept = [r for r in axes_records if not r[2]]
        log(f"  strategy code (margin rule <= {args.margin_rule} cm, then confidence < {args.threshold}): "
            f"sent to the path computer {len(sent)}/{len(axes_records)} ({100 * len(sent) / len(axes_records):.0f}%), "
            f"of which by the margin rule {len(results.get(('code', 'sent by the margin rule'), []))} and by the confidence level {len(results.get(('code', 'sent by the confidence level'), []))}; "
            f"unclear moves sent {100 * sum(r[2] for r in uncl) / max(1, len(uncl)):.0f}%, clear moves sent {100 * sum(r[2] for r in clear) / max(1, len(clear)):.0f}%; "
            f"kept answers {len(kept)}, accuracy {100 * sum(r[1] for r in kept) / max(1, len(kept)):.1f}%")
    if args.strategy == "option":
        esc_u = 100 * sum(r[2] for r in uncl) / len(uncl) if uncl else float("nan")
        esc_c = 100 * sum(r[2] for r in clear) / len(clear) if clear else float("nan")
        acc_c = 100 * sum(r[1] for r in clear if not r[2]) / max(1, sum(not r[2] for r in clear))
        acc_u = 100 * sum(r[1] for r in uncl if not r[2]) / max(1, sum(not r[2] for r in uncl))
        log(f"  strategy option ({args.path_wording}): path computer chosen on unclear moves {esc_u:.1f}%, on clear moves {esc_c:.1f}%;")
        log(f"    pair accuracy when not escalated: clear {acc_c:.1f}%, unclear {acc_u:.1f}%")
        if esc_u < 100 - 5: issues.append(f"path computer missed on unclear moves: {100 - esc_u:.1f} %")
        if esc_c > 5: issues.append(f"path computer called on clear moves: {esc_c:.1f} %")
    log("  strategy threshold, swept on the top probability of the axes answer (non-escalated answers):")
    log(f"    {'level':>5} {'unclear moves triggered':>24} {'clear moves triggered':>22} {'accuracy of kept answers':>25} {'kept answers':>12}")
    base = [r for r in axes_records if not r[2]]
    for tau in (0.4, 0.5, 0.6, 0.7, 0.8):
        trig_u = [r for r in base if r[0] and r[3] < tau]; trig_c = [r for r in base if not r[0] and r[3] < tau]
        kept = [r for r in base if r[3] >= tau]
        n_u = sum(r[0] for r in base); n_c = sum(not r[0] for r in base)
        log(f"    {tau:>5.1f} {100 * len(trig_u) / max(1, n_u):>23.1f}% {100 * len(trig_c) / max(1, n_c):>21.1f}% "
            f"{100 * sum(r[1] for r in kept) / max(1, len(kept)):>24.1f}% {len(kept):>12}")
    log("  pair accuracy of non-escalated answers by pair margin:")
    by_m = defaultdict(list)
    for r in base: by_m[r[4]].append(r[1])
    for m in sorted(by_m): log(f"    pair margin {m:>2} cm  n={len(by_m[m]):>3} accuracy={100 * sum(by_m[m]) / len(by_m[m]):6.1f}%  mean p={statistics.mean(r[3] for r in base if r[4] == m):.3f}")
    log("  latency per sub-question (end to end):")
    for step, lat in step_lat.items():
        ms = [1000 * x for x in lat]
        log(f"    {step:<20} n={len(ms):>3} mean={statistics.mean(ms):6.0f} ms median={statistics.median(ms):6.0f} ms p95={percentile_95(ms):6.0f} ms max={max(ms):6.0f} ms")
    log("  success rate and latency per question (every answer, also those a generic request does not use):")
    for name in ["q1", "axes"] + [f"{kind}_{ax}" for ax in AXES for kind in ("sign", "step")]:
        oks = question_ok.get(name)
        if not oks:
            continue
        line = f"    {name:<8} n={len(oks):>3} success={100 * sum(oks) / len(oks):6.1f}%"
        if question_lat.get(name):
            ms = [1000 * x for x in question_lat[name]]
            line += f" mean={statistics.mean(ms):6.0f} ms median={statistics.median(ms):6.0f} ms p95={percentile_95(ms):6.0f} ms max={max(ms):6.0f} ms"
        else:
            line += " (answered in one batch: see req2)"
        log(line)
    totals = [1000 * x for x in step_lat["total per case"]]
    log("  overall:")
    log(f"    {len(cases)} cases in {run_s:.1f} s, logging included: {len(cases) / run_s:.2f} decisions per second, {answered / run_s:.1f} questions per second ({answered} questions)")
    log(f"    time per case: mean {statistics.mean(totals):.0f} ms, median {statistics.median(totals):.0f} ms, p95 {percentile_95(totals):.0f} ms, max {max(totals):.0f} ms")
    log(f"    start-up: engine load {load_s:.1f} s, warm-up {warm_ms:.0f} ms, warm-up of the execution paths {paths_s:.2f} s, fixed prefixes {prefill_s:.2f} s")
    log(f"    tokens: {sum(asker.input_tokens)} in the prompts, {sum(asker.computed_tokens)} computed ({100 * sum(asker.computed_tokens) / max(1, sum(asker.input_tokens)):.0f}%)")
    log(f"    peak GPU memory: {ask_semif.q.gpu_memory()['peak_allocated_gib']:.2f} GiB allocated, {ask_semif.q.gpu_memory()['peak_reserved_gib']:.2f} GiB reserved")
    log("  ISSUES:" + ("" if issues else " none"))
    for it in issues: log(f"    - {it}")
    if wrong:
        log(f"  wrong answers ({len(wrong)}):")
        for w in wrong: log(f"    {w[0]:<14} {w[1]:<8} {w[2]}")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
