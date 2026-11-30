#!/usr/bin/env python3
"""Pick-and-place with diagonal moves, margin tracking, issue flags and escalation to the world-model planner.

Builds on the final wording of test_pick_place.py (goal with ordered rules, situation with the finger state
written as what it allows, options with preconditions) and on the pair chain of test_3d_distance.py stage 7:

  q0 (gate design only)  : "is the situation complete and consistent?"            yes / no
  q1                      : "what should the robot do next?"                      6 actions (+ "ask the planner" in the option design)
  a  (when q1 is a move)  : axis or pair of axes with the most to move             X / Y / Z / XY / XZ / YZ
  b  per chosen axis      : direction                                              +A / -A
  c  per chosen axis      : step size without going past the object                5 / 10 / 20 cm

Escalation to the LeWorldModel + CEM planner, three designs compared with ``--escalation``:
  option    : a 7th option in q1, "ask the world-model planner", plus a rule for it in the goal
  gate      : a yes/no question q0 before q1; "no" escalates
  threshold : no extra option; escalate when the top probability of q1 is below ``--threshold``
  none      : no escalation
The top probability of q1 is logged in every design, so the threshold can be swept in the summary.

Three unclear situations are generated next to the eight clear phases (``--no-unclear`` to skip them):
holding state unknown, cube not visible, sensors in conflict. Their expected answer is the escalation.

Offsets are drawn freely (4 to 20 cm per non-zero axis). The margins that matter are recorded and the
summary splits the movement accuracy by margin bucket (< 2 cm flagged as a tracked issue):
  top margin  : gap between the two largest offsets (decides the axis in 1-D moves of the earlier scripts)
  pair margin : gap between the 2nd and 3rd largest offsets (decides which axis joins the pair)

    .venv/bin/python tests/6.test_pick_place_diag/test_pick_place_diag.py --stages 3 --n 4 --escalation option
    .venv/bin/python tests/6.test_pick_place_diag/test_pick_place_diag.py --stages 3 --n 18 --escalation option      # ~200 cases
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

# ask_openjev.py and openjev_4bit.py are in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ask_openjev

AXES = ("X", "Y", "Z")
STEP_SIZES = [5, 10, 20]
STEP_OPTIONS = {f"{v} cm": f"move {v} cm along the axis" for v in STEP_SIZES}
ISSUE_ACCURACY = 95.0  # % below which a phase, a sub-question or a margin bucket is flagged
ISSUE_RATE = 5.0       # % above which false / missed escalations are flagged

# --------------------------------------------------------------------------------------------
# Actions, phases, goal, situation
# --------------------------------------------------------------------------------------------
ESCALATE = "ask the world-model planner"
ACTIONS = {
    "open the gripper": "open the shut fingers of the empty gripper, so that it becomes able to grasp",
    "move toward the cube": "move the empty gripper toward the cube",
    "close the gripper on the cube": "close the open fingers on the cube to grasp it; only possible if the gripper is open and at the cube",
    "move toward the target": "move the gripper, holding the cube, toward the target",
    "release the cube": "open the fingers to put the cube down; only when the gripper holds the cube on the target",
    "nothing, the task is finished": "the cube is on the target and the gripper holds nothing",
}
ESCALATE_DESCRIPTION = ("the current situation is incomplete, contradictory or matches none of the rules: "
                        "run the LeWorldModel + CEM planner to decide")

# name: (gripper open, holding, at cube, cube on target, expected action)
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
UNCLEAR = ["unknown_holding", "cube_not_visible", "sensor_conflict"]

GOAL_RULES = ("Pick up the cube with the gripper and place it on the target. Rules for the next action, checked in this order: "
              "first, if the cube is on the target and the gripper holds nothing, the task is finished. "
              "Second, if the gripper is closed and holds nothing, the only possible action is to open the gripper, "
              "whatever its position: a closed empty gripper can neither grasp nor carry. "
              "Then: if the gripper is open, holds nothing and is not at the cube, move toward the cube; "
              "if the gripper is open, holds nothing and is at the cube, close the gripper on the cube; "
              "if the gripper holds the cube and the cube is not on the target, move toward the target; "
              "if the gripper holds the cube and the cube is on the target, release the cube.")
GOAL_ESCALATION_RULE = {
    "v1": (" Last, if the current situation is incomplete, contradictory or matches none of the rules above, "
           "ask the world-model planner."),
    "v2": (" Last, if the current situation says that a fact is unknown, that an object is not visible, or that two sensors "
           "disagree, do not pick an action: ask the world-model planner."),
}
ESCALATE_DESCRIPTION_V2 = ("the situation says that a fact is unknown, that an object is not visible or that two sensors disagree: "
                           "run the LeWorldModel + CEM planner to decide")
GATE_QUESTIONS = {
    "v1": ("Is the current situation complete and consistent, so that exactly one of the rules applies "
           "and the next action can be decided?"),                       # "no" escalates
    "v2": ("Does the current situation say that a fact is unknown, that an object is not visible, "
           "or that two sensors disagree?"),                              # "yes" escalates
}


def disp(d, sort=False):
    items = [(a, v) for a, v in zip(AXES, d) if v]
    if sort:
        items.sort(key=lambda av: -abs(av[1]))
    parts = [f"{abs(v)} cm in the {'+' if v > 0 else '-'}{a} direction" for a, v in items]
    return ", ".join(parts) if parts else "0 cm"


CONFLICT_WORDING = {"explicit": True}  # set from the command line


def situation_text(case):
    ph = case["phase"]
    if ph == "unknown_holding":
        return ("The gripper is closed. Whether it holds the cube is unknown: the finger sensor gives no reading. "
                f"The cube is not on the target: it would have to move {disp(case['d_target'])} to be on it.")
    if ph == "cube_not_visible":
        return ("The gripper is open and holds nothing; its fingers are ready to close on the cube. "
                "The cube is not visible: its position is unknown. The cube is not on the target.")
    if ph == "sensor_conflict":
        return ("The gripper is closed and its finger sensor reports holding the cube, but the camera sees the cube on the table, "
                f"{disp(case['d_cube'])} from the gripper."
                + (" The finger sensor and the camera disagree about where the cube is." if CONFLICT_WORDING["explicit"] else "")
                + f" The cube is not on the target: it would have to move {disp(case['d_target'])} to be on it.")
    g_open, holding, at_cube, on_target = case["open"], case["holding"], case["at_cube"], case["on_target"]
    s = []
    if on_target:
        s.append("The cube is on the target." if not holding else "The cube is on the target (0 cm to move), still held by the gripper.")
    if holding:
        s.append("The gripper is closed on the cube and holds it.")
        if not on_target:
            s.append(f"To bring the cube to the target, the gripper must move {disp(case['d_target'])}.")
    else:
        s.append("The gripper is open and holds nothing; its fingers are ready to close on the cube." if g_open else
                 "The gripper is closed and holds nothing: its fingers are shut on nothing, so it cannot grasp the cube until it opens.")
        if at_cube:
            s.append("The gripper is at the cube (0 cm to move to reach it).")
        elif on_target:
            s.append(f"The gripper is away from the cube, {disp(case['d_cube'])} from it.")
        else:
            s.append(f"To reach the cube, the gripper must move {disp(case['d_cube'])}.")
        if not on_target:
            s.append(f"The cube is not on the target: it would have to move {disp(case['d_target'])} to be on it.")
    return " ".join(s)


def build_state(case, with_escalation_rule, wording="v1"):
    goal = GOAL_RULES + (GOAL_ESCALATION_RULE[wording] if with_escalation_rule else "")
    return f"Goal: {goal}\n\nCurrent situation: {situation_text(case)}"


# --------------------------------------------------------------------------------------------
# Cases and ground truth
# --------------------------------------------------------------------------------------------
def offsets(k, rng):
    """k non-zero axes, magnitudes 4..20 cm, no margin constraint (margins are tracked instead)."""
    d = [0, 0, 0]
    for a in rng.sample(range(3), k):
        d[a] = rng.choice([-1, 1]) * rng.randint(4, 20)
    return tuple(d)


def margins(d):
    mags = sorted((abs(v) for v in d if v), reverse=True)
    top = mags[0] - mags[1] if len(mags) >= 2 else None
    pair = mags[1] - mags[2] if len(mags) >= 3 else None
    return top, pair


def best_axis_sets(d):
    """All optimal axis sets: the single non-zero axis, or every pair of axes whose offsets sum to the maximum."""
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


def make_cases(k, n_per_phase, seed, include_unclear, phases=None):
    rng = random.Random(seed * 10 + k)
    cases = []
    for phase, (g_open, holding, at_cube, on_target, expected) in PHASES.items():
        for _ in range(n_per_phase):
            d_cube = (0, 0, 0) if at_cube else offsets(k, rng)
            d_target = (0, 0, 0) if on_target else offsets(k, rng)
            if phases is not None and phase not in phases:
                continue  # the random draws above keep the generated cases identical to an unrestricted run
            cases.append(dict(phase=phase, clear=True, open=g_open, holding=holding, at_cube=at_cube, on_target=on_target,
                              expected=expected, d_cube=d_cube, d_target=d_target))
    if include_unclear:
        for phase in UNCLEAR:
            for _ in range(n_per_phase):
                cases.append(dict(phase=phase, clear=False, open=None, holding=None, at_cube=False, on_target=False,
                                  expected=ESCALATE, d_cube=offsets(k, rng), d_target=offsets(k, rng)))
    rng.shuffle(cases)
    return cases


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="*", type=int, default=[3], choices=[1, 2, 3], help="number of non-zero axes")
    parser.add_argument("--n", type=int, default=4, help="cases per phase (8 clear phases + 3 unclear)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--escalation", default="option", choices=["option", "gate", "threshold", "none"])
    parser.add_argument("--threshold", type=float, default=0.7, help="threshold design: escalate when the top probability of q1 is below this")
    parser.add_argument("--no-unclear", action="store_true", help="do not generate the unclear situations")
    parser.add_argument("--phases", nargs="*", default=None, choices=list(PHASES), help="restrict the clear phases generated")
    parser.add_argument("--sort-displacements", action="store_true", help="movement state: list the displacements largest first")
    parser.add_argument("--escalation-wording", default="v2", choices=["v1", "v2"],
                        help="v1: 'incomplete, contradictory'; v2: names the surface features (unknown fact, object not visible, sensors disagree)")
    parser.add_argument("--conflict-wording", default="explicit", choices=["explicit", "implicit"],
                        help="sensor-conflict situation: state 'the finger sensor and the camera disagree' or leave the conflict implicit")
    parser.add_argument("--target-sentence", default="reach", choices=["reach", "bring"],
                        help="movement state toward the target: 'To reach the target, the gripper must move ...' (stage-7 template) or 'To bring the cube to the target, ...'")
    parser.add_argument("--chain-state", default="stage7", choices=["stage7", "status"],
                        help="state of the movement questions: stage-7 format with the axes prefix, or gripper status + displacement")
    parser.add_argument("--model", default=ask_openjev.q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    CONFLICT_WORDING["explicit"] = args.conflict_wording == "explicit"

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_pick_place_diag_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line); log_file.write(line + "\n"); log_file.flush()

    log(f"OpenJev-4B (4-bit) pick-and-place with diagonals and escalation, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    engine, load_s = ask_openjev.load_engine(args.model, args.device)
    log(f"engine loaded in {load_s:.1f} s; warm-up {1000 * ask_openjev.ask(engine, 'warm-up', 'Is this a warm-up?', None, 'noul')['model_seconds']:.0f} ms")

    q1_options = dict(ACTIONS)
    if args.escalation == "option":
        q1_options[ESCALATE] = ESCALATE_DESCRIPTION if args.escalation_wording == "v1" else ESCALATE_DESCRIPTION_V2
    with_rule = args.escalation in ("option", "gate")
    GATE_Q = GATE_QUESTIONS[args.escalation_wording]
    gate_escalates_on = "no" if args.escalation_wording == "v1" else "yes"
    PAIR_Q = ("Along which axis or pair of axes does the gripper have the most to move toward the {ref}? "
              "Use a pair whenever two axes both have something to move; use a single axis only if it is the only one.")
    PAIR_OPTIONS = {"X": "the X axis only", "Y": "the Y axis only", "Z": "the Z axis only",
                    "XY": "the X and Y axes at once", "XZ": "the X and Z axes at once", "YZ": "the Y and Z axes at once"}

    results = defaultdict(list)   # key -> list of (ok, p)
    step_lat = defaultdict(list)
    pmax_clear, pmax_unclear = [], []   # top probability of q1, for the threshold sweep
    wrong = []                          # compact list of every wrong answer (edge cases)
    margin_rows = defaultdict(list)     # (metric, bucket) -> list of ok

    def bucket(m):
        if m is None: return "n/a"
        if m < 2: return "< 2 cm"
        if m < 3: return "2-3 cm"
        return ">= 3 cm"

    def acc(rows):
        return 100 * sum(ok for ok, _ in rows) / len(rows) if rows else float("nan")

    for stage in args.stages:
        cases = make_cases(stage, args.n, args.seed, not args.no_unclear, args.phases)
        log("\n" + "=" * 100 + f"\nstage {stage}: {len(cases)} cases ({args.n} per phase), escalation design: {args.escalation}\n" + "=" * 100)
        for i, case in enumerate(cases):
            state = build_state(case, with_rule, args.escalation_wording)
            top_m, pair_m = margins(case["d_cube"] if not case["holding"] else case["d_target"])
            log(f"\n[stage {stage}] case {i + 1}/{len(cases)} phase={case['phase']} expected={case['expected']!r} "
                f"gripper->cube={case['d_cube']} cube->target={case['d_target']} margins top={top_m} pair={pair_m}")
            if i < 3:
                log("  state:\n" + "\n".join("  | " + ln for ln in state.splitlines()))
            lat = {}
            escalated = False
            # ---- q0: gate ----
            if args.escalation == "gate":
                t0 = time.perf_counter()
                g = ask_openjev.ask(engine, state, GATE_Q, None, "noul")
                lat["q0 gate"] = time.perf_counter() - t0
                escalated = g["selected"] == gate_escalates_on
                ok_g = escalated == (not case["clear"])
                results[("gate", stage, "q0 gate")].append((ok_g, g["probability"]))
                log(f"  q0 gate ({args.escalation_wording}): got={g['selected']} p={g['probability']:.3f} -> {'escalate' if escalated else 'proceed'} {'OK' if ok_g else 'WRONG'}")
                if not ok_g: wrong.append((stage, case["phase"], "q0 gate", f"got {g['selected']} p={g['probability']:.2f}"))
            # ---- q1 ----
            selected = ESCALATE if escalated else None
            if not escalated:
                t0 = time.perf_counter()
                ans = ask_openjev.ask(engine, state, "What should the robot do next?", q1_options, "choice")
                lat["q1 next action"] = time.perf_counter() - t0
                selected = ans["selected"]
                (pmax_clear if case["clear"] else pmax_unclear).append(ans["probability"])
                if args.escalation == "threshold" and ans["probability"] < args.threshold:
                    selected = ESCALATE
                    log(f"  q1: top option {ans['selected']!r} p={ans['probability']:.3f} < {args.threshold} -> escalate")
                top = ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:3])
            ok1 = selected == case["expected"]
            results[("q1", stage, "all")].append((ok1, ans["probability"] if not escalated else float("nan")))
            results[("q1-phase", stage, case["phase"])].append((ok1, ans["probability"] if not escalated else float("nan")))
            if case["clear"]:
                results[("escalation", stage, "false escalation on clear cases")].append((selected == ESCALATE, float("nan")))
            else:
                results[("escalation", stage, "escalation on unclear cases")].append((selected == ESCALATE, float("nan")))
            if not escalated:
                log(f"  q1: got={selected!r:<34} p={ans['probability']:.3f} {'OK' if ok1 else 'WRONG'}  ({top})")
            if not ok1:
                wrong.append((stage, case["phase"], "q1", f"got {selected!r}" + (f" p={ans['probability']:.2f}" if not escalated else "")))
            # ---- movement chain ----
            end_to_end = ok1
            if selected in ("move toward the cube", "move toward the target"):
                ref = "cube" if selected == "move toward the cube" else "target"
                d = case["d_cube"] if ref == "cube" else case["d_target"]
                if all(v == 0 for v in d):
                    log(f"  movement toward the {ref} skipped: nothing to move"); end_to_end = False
                else:
                    if ref == "target" and args.target_sentence == "bring":
                        move_sentence = f"To bring the cube to the target, the gripper must move {disp(d)}."
                    else:
                        move_sentence = f"To reach the {ref}, the gripper must move {disp(d, args.sort_displacements)}."
                    if args.chain_state == "stage7":
                        chain_state = "3-D Cartesian axes X, Y, Z, centimeters. " + move_sentence
                    else:
                        status = "The gripper is closed on the cube and holds it." if case["holding"] else "The gripper is open and holds nothing."
                        chain_state = status + " " + move_sentence
                    expected_sets = best_axis_sets(d)
                    t0 = time.perf_counter()
                    a = ask_openjev.ask(engine, chain_state, PAIR_Q.format(ref=ref), PAIR_OPTIONS, "choice")
                    lat["a axes"] = time.perf_counter() - t0
                    axes = a["selected"]; ok_a = axes in expected_sets
                    results[("chain", stage, "a axes")].append((ok_a, a["probability"]))
                    results[("chain", stage, f"a axes ({'single' if len(next(iter(expected_sets))) == 1 else 'pair'} expected)")].append((ok_a, a["probability"]))
                    tm, pm = margins(d)
                    margin_rows[("top margin", bucket(tm))].append(ok_a)
                    if pm is not None: margin_rows[("pair margin", bucket(pm))].append(ok_a)
                    log(f"  a axes toward the {ref}: expected={'/'.join(sorted(expected_sets))} got={axes} p={a['probability']:.3f} {'OK' if ok_a else 'WRONG'}  "
                        f"(top margin {tm}, pair margin {pm})")
                    if not ok_a: wrong.append((stage, case["phase"], "a axes", f"d={d} expected {'/'.join(sorted(expected_sets))} got {axes} p={a['probability']:.2f} margins top={tm} pair={pm}"))
                    lat["b signs"] = 0.0; lat["c steps"] = 0.0
                    for ax in axes:
                        ai = AXES.index(ax)
                        if d[ai] == 0:
                            log(f"  b/c skipped for {ax}: no offset"); end_to_end = False; continue
                        exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                        t0 = time.perf_counter()
                        b = ask_openjev.ask(engine, chain_state, f"Along the {ax} axis, in which direction must the gripper move toward the {ref}?",
                                            {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice")
                        lat["b signs"] += time.perf_counter() - t0
                        ok_b = b["selected"] == exp_sign
                        results[("chain", stage, "b sign")].append((ok_b, b["probability"]))
                        log(f"  b sign along {ax}: expected={exp_sign} got={b['selected']} p={b['probability']:.3f} {'OK' if ok_b else 'WRONG'}")
                        if not ok_b: wrong.append((stage, case["phase"], "b sign", f"d={d} axis {ax} got {b['selected']} p={b['probability']:.2f}"))
                        remaining = abs(d[ai]); exp_step = f"{best_step(remaining)} cm"
                        t0 = time.perf_counter()
                        c = ask_openjev.ask(engine, chain_state,
                                            f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size brings it as close "
                                            f"as possible to the {ref} without going past it?", STEP_OPTIONS, "choice")
                        lat["c steps"] += time.perf_counter() - t0
                        ok_c = c["selected"] == exp_step
                        results[("chain", stage, "c step (no overshoot)")].append((ok_c, c["probability"]))
                        log(f"  c step along {ax} (remaining {remaining} cm): expected={exp_step} got={c['selected']} p={c['probability']:.3f} {'OK' if ok_c else 'WRONG'}")
                        if not ok_c: wrong.append((stage, case["phase"], "c step", f"remaining {remaining} cm got {c['selected']} p={c['probability']:.2f}"))
                        end_to_end = end_to_end and ok_a and ok_b and ok_c
            results[("chain", stage, "end to end")].append((end_to_end, float("nan")))
            for k, v in lat.items(): step_lat[k].append(v)
            step_lat["total per case"].append(sum(lat.values()))

        # ---- stage summary ----
        issues = []
        log(f"\n--- stage {stage} summary (escalation design: {args.escalation}) ---")
        log("  next action, per phase:")
        for phase in list(PHASES) + ([] if args.no_unclear else UNCLEAR):
            rows = results.get(("q1-phase", stage, phase), [])
            if not rows: continue
            ps = [p for _, p in rows if p == p]
            line = f"    {phase:<22} n={len(rows):>3} accuracy={acc(rows):6.1f}%" + (f" mean p={statistics.mean(ps):.3f}" if ps else "")
            log(line)
            if acc(rows) < ISSUE_ACCURACY: issues.append(f"phase {phase}: {acc(rows):.1f} %")
        log(f"  next action, all: n={len(results[('q1', stage, 'all')])} accuracy={acc(results[('q1', stage, 'all')]):.1f}%")
        for k, rows in sorted(results.items()):
            if k[0] in ("gate", "chain") and k[1] == stage:
                ps = [p for _, p in rows if p == p]
                log(f"  {k[2]:<30} n={len(rows):>3} accuracy={acc(rows):6.1f}%" + (f" mean p={statistics.mean(ps):.3f}" if ps else ""))
                if acc(rows) < ISSUE_ACCURACY and k[2] != "end to end": issues.append(f"{k[2]}: {acc(rows):.1f} %")
        for k, rows in sorted(results.items()):
            if k[0] == "escalation" and k[1] == stage:
                rate = 100 * sum(ok for ok, _ in rows) / len(rows)
                log(f"  {k[2]:<36} n={len(rows):>3} rate={rate:6.1f}%")
                if "false" in k[2] and rate > ISSUE_RATE: issues.append(f"{k[2]}: {rate:.1f} %")
                if "unclear" in k[2] and rate < 100 - ISSUE_RATE: issues.append(f"missed escalations on unclear cases: {100 - rate:.1f} %")
        if pmax_clear:
            log("  threshold sweep on the top probability of q1 (clear cases: should stay above; unclear: should fall below):")
            for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
                fa = 100 * sum(p < tau for p in pmax_clear) / len(pmax_clear)
                det = (100 * sum(p < tau for p in pmax_unclear) / len(pmax_unclear)) if pmax_unclear else float("nan")
                log(f"    tau={tau:.1f}: clear cases below tau {fa:5.1f}%   unclear cases below tau {det:5.1f}%")
        if margin_rows:
            log("  movement accuracy (step a) by margin bucket:")
            for (metric, b), oks in sorted(margin_rows.items()):
                a_ = 100 * sum(oks) / len(oks)
                log(f"    {metric:<12} {b:<8} n={len(oks):>3} accuracy={a_:6.1f}%")
                if a_ < ISSUE_ACCURACY: issues.append(f"{metric} {b}: {a_:.1f} % (n={len(oks)})")
        log("  latency per sub-question (end to end):")
        for step, lat in step_lat.items():
            ms = [1000 * x for x in lat]
            log(f"    {step:<20} n={len(ms):>3} mean={statistics.mean(ms):6.0f} ms median={statistics.median(ms):6.0f} ms")
        log("  ISSUES:" + ("" if issues else " none"))
        for it in issues: log(f"    - {it}")
        if wrong:
            log(f"  wrong answers ({len(wrong)}):")
            for w in wrong: log(f"    stage {w[0]} {w[1]:<22} {w[2]:<10} {w[3]}")
        step_lat.clear(); pmax_clear.clear(); pmax_unclear.clear(); wrong.clear(); margin_rows.clear()

    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
