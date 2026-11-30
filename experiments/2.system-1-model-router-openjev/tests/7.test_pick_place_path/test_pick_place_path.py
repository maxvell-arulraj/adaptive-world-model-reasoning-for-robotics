#!/usr/bin/env python3
"""Pick-and-place with diagonal moves and escalation to the path computer (LeWorldModel + CEM) when the move is unclear.

Same structure as test_pick_place_diag.py (goal with ordered rules, current situation with the finger state as an
affordance, next-action question with six described actions, then the movement chain with axis pairs), without the
situation gate. The escalation is at the movement level: when it is not clear how to move, the router should hand
the move to the path computer. The ground truth for "unclear" is the resolution limit found in the earlier scripts:
with three non-zero offsets, the gap between the 2nd and 3rd largest offsets (the one deciding which axis joins the
pair) is below 2 cm.

Two strategies are compared:

  option    : the axes question has a 7th option, "call the path computer for a refined calculation"; the model
              is expected to choose it by itself on unclear moves (``--path-wording a1|a2|a3`` tries three wordings
              of the rule that tells it when)
  threshold : no extra option; the code triggers the path computer when the top probability of the axes answer is
              below a level. The top probability is recorded in every run, so the summary sweeps the level and
              reports detection of unclear moves, false triggers on clear moves and the accuracy of what is kept.
  code      : the recommended router behaviour after the investigation: the code sends the move to the path computer
              when the pair margin is <= ``--margin-rule`` cm (default 2) without asking; otherwise it asks the plain
              axes question and sends the move when the top probability is below ``--threshold`` (default 0.5).

``--close-share`` sets the share of movement cases generated with a pair margin below 2 cm (default 0.5).

    .venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy threshold
    .venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy option --path-wording a2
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
UNCLEAR_MARGIN_CM = 2
ISSUE_ACCURACY = 95.0

# --------------------------------------------------------------------------------------------
# Actions, phases, goal, situation (as in test_pick_place_diag.py)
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
# Main
# --------------------------------------------------------------------------------------------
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
    parser.add_argument("--execution-mode", default="expanded", choices=["expanded", "shared_prefix"],
                        help="OpenJev execution mode for every request")
    parser.add_argument("--movement", default="adaptive", choices=["adaptive", "generic"],
                        help="adaptive: axes, then sign and step per chosen axis; generic: one request with 7 fixed questions")
    parser.add_argument("--model", default=ask_openjev.q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_pick_place_path_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line); log_file.write(line + "\n"); log_file.flush()

    log(f"OpenJev-4B (4-bit) pick-and-place, diagonal moves, escalation to the path computer, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"execution mode {args.execution_mode}, movement {args.movement}")
    log(f"args: {vars(args)}")
    engine, load_s = ask_openjev.load_engine(args.model, args.device, args.execution_mode)
    log(f"engine loaded in {load_s:.1f} s; warm-up {1000 * ask_openjev.ask(engine, 'warm-up', 'Is this a warm-up?', None, 'noul')['model_seconds']:.0f} ms")

    pair_options = dict(PAIR_OPTIONS)
    pair_q = PAIR_Q_BASE
    if args.strategy == "option":
        pair_options[PATH_COMPUTER] = PATH_DESCRIPTIONS[args.path_wording]
        pair_q = PAIR_Q_BASE + PAIR_Q_RULE[args.path_wording]
    log(f"axes question: {pair_q}")
    log(f"axes options: {list(pair_options)}")

    results = defaultdict(list)
    step_lat = defaultdict(list)
    axes_records = []   # (unclear, ok_pair, escalated, p_top, margin) for the sweep and the per-margin tables
    wrong = []

    def acc(rows):
        return 100 * sum(ok for ok, _ in rows) / len(rows) if rows else float("nan")

    cases = make_cases(args.n, args.seed, args.close_share, args.phases)
    log("\n" + "=" * 100 + f"\n{len(cases)} cases, strategy {args.strategy}" + (f" ({args.path_wording})" if args.strategy == "option" else "") + "\n" + "=" * 100)
    for i, case in enumerate(cases):
        state = f"Goal: {GOAL}\n\nCurrent situation: {situation_text(case)}"
        d_move = case["d_target"] if case["holding"] else case["d_cube"]
        top_m, pair_m = margins(d_move)
        unclear = pair_m is not None and pair_m < UNCLEAR_MARGIN_CM
        log(f"\n[case {i + 1}/{len(cases)}] phase={case['phase']} expected={case['expected']!r} move offsets={d_move} "
            f"margins top={top_m} pair={pair_m} -> {'UNCLEAR move (path computer expected)' if unclear else 'clear move'}")
        if i < 2:
            log("  state:\n" + "\n".join("  | " + ln for ln in state.splitlines()))
        lat = {}
        t0 = time.perf_counter()
        ans = ask_openjev.ask(engine, state, "What should the robot do next?", ACTIONS, "choice")
        lat["req1 next action"] = time.perf_counter() - t0
        answers_line = {"q1": (ans["selected"], round(ans["probability"], 3))}
        ok1 = ans["selected"] == case["expected"]
        results[("q1", case["phase"])].append((ok1, ans["probability"]))
        log(f"  q1: got={ans['selected']!r:<34} p={ans['probability']:.3f} {'OK' if ok1 else 'WRONG'}")
        if not ok1: wrong.append((case["phase"], "q1", f"got {ans['selected']!r} p={ans['probability']:.2f}"))
        safe = ok1
        if ans["selected"] in ("move toward the cube", "move toward the target"):
            ref = "cube" if ans["selected"] == "move toward the cube" else "target"
            d = case["d_cube"] if ref == "cube" else case["d_target"]
            chain_state = f"3-D Cartesian axes X, Y, Z, centimeters. To reach the {ref}, the gripper must move {disp(d)}."
            if args.state_flag and unclear:
                chain_state += " Two of these displacements are within 2 cm of each other."
            if i < 2: log(f"  movement state: {chain_state}")
            expected_sets = best_axis_sets(d)
            if args.strategy == "code" and pair_m is not None and pair_m <= args.margin_rule:
                log(f"  a axes: pair margin {pair_m} cm <= {args.margin_rule} -> path computer called by the code (no question asked)")
                axes_records.append((unclear, False, True, float("nan"), pair_m))
                results[("code", "sent by the margin rule")].append((True, float("nan")))
                results[("safe", "decision safe (correct pair, or path computer on an unclear move)")].append((unclear, float("nan")))
                log(f"  ANSWERS {answers_line}")
                for k, v in lat.items(): step_lat[k].append(v)
                step_lat["total per case"].append(sum(lat.values()))
                continue
            generic = None
            if args.movement == "generic":
                qs = {"axes": {"type": "choice", "instructions": pair_q.format(ref=ref), "criteria": pair_options}}
                for ax in AXES:
                    qs[f"sign_{ax}"] = {"type": "choice", "instructions": f"Along the {ax} axis, in which direction must the gripper move toward the {ref}?",
                                        "criteria": {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}}
                    qs[f"step_{ax}"] = {"type": "choice", "instructions": f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size "
                                        f"brings it as close as possible to the {ref} without going past it?", "criteria": STEP_OPTIONS}
                t0 = time.perf_counter()
                res = engine.predict({"state": chain_state, "questions": qs})
                lat["req2 movement (7 questions)"] = time.perf_counter() - t0
                generic = {k: {"selected": v["choice"], "probability": v["probabilities"][v["choice"]], "probabilities": v["probabilities"]}
                           for k, v in res["answers"].items()}
                a = generic["axes"]
            else:
                t0 = time.perf_counter()
                a = ask_openjev.ask(engine, chain_state, pair_q.format(ref=ref), pair_options, "choice")
                lat["a axes"] = time.perf_counter() - t0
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
            if not escalated and generic is None:
                lat["b signs"] = 0.0; lat["c steps"] = 0.0
            if not escalated:
                for ax in a["selected"]:
                    ai = AXES.index(ax)
                    if d[ai] == 0: continue
                    exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                    if generic is not None:
                        b = generic[f"sign_{ax}"]
                    else:
                        t0 = time.perf_counter()
                        b = ask_openjev.ask(engine, chain_state, f"Along the {ax} axis, in which direction must the gripper move toward the {ref}?",
                                            {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice")
                        lat["b signs"] += time.perf_counter() - t0
                    ok_b = b["selected"] == exp_sign
                    results[("chain", "b sign")].append((ok_b, b["probability"]))
                    if not ok_b: wrong.append((case["phase"], "b sign", f"d={d} axis {ax} got {b['selected']} p={b['probability']:.2f}"))
                    remaining = abs(d[ai]); exp_step = f"{best_step(remaining)} cm"
                    if generic is not None:
                        c = generic[f"step_{ax}"]
                    else:
                        t0 = time.perf_counter()
                        c = ask_openjev.ask(engine, chain_state,
                                            f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size brings it as close "
                                            f"as possible to the {ref} without going past it?", STEP_OPTIONS, "choice")
                        lat["c steps"] += time.perf_counter() - t0
                    ok_c = c["selected"] == exp_step
                    results[("chain", "c step (no overshoot)")].append((ok_c, c["probability"]))
                    if not ok_c: wrong.append((case["phase"], "c step", f"remaining {remaining} cm got {c['selected']} p={c['probability']:.2f}"))
                    log(f"  {ax}: sign {b['selected']} p={b['probability']:.2f} {'OK' if ok_b else 'WRONG'}; step {c['selected']} (remaining {remaining} cm) p={c['probability']:.2f} {'OK' if ok_c else 'WRONG'}")
        results[("safe", "decision safe (correct pair, or path computer on an unclear move)")].append((safe, float("nan")))
        if "a" in locals() and lat.get("a axes") is not None or lat.get("req2 movement (7 questions)") is not None:
            answers_line["axes"] = (a["selected"], round(a["probability"], 3))
            if generic is not None:
                for k in ("sign_X", "step_X", "sign_Y", "step_Y", "sign_Z", "step_Z"):
                    answers_line[k] = (generic[k]["selected"], round(generic[k]["probability"], 3))
        log(f"  ANSWERS {answers_line}")
        for k, v in lat.items(): step_lat[k].append(v)
        step_lat["total per case"].append(sum(lat.values()))

    # ---- summary ----
    issues = []
    log("\n--- summary ---")
    for phase in PHASES:
        rows = results.get(("q1", phase), [])
        if rows:
            log(f"  next action {phase:<14} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
            if acc(rows) < ISSUE_ACCURACY: issues.append(f"next action {phase}: {acc(rows):.1f} %")
    for k, rows in sorted(results.items()):
        if k[0] in ("chain", "safe"):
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
        log(f"    {step:<20} n={len(ms):>3} mean={statistics.mean(ms):6.0f} ms median={statistics.median(ms):6.0f} ms")
    log("  ISSUES:" + ("" if issues else " none"))
    for it in issues: log(f"    - {it}")
    if wrong:
        log(f"  wrong answers ({len(wrong)}):")
        for w in wrong: log(f"    {w[0]:<14} {w[1]:<8} {w[2]}")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
