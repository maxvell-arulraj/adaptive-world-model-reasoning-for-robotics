#!/usr/bin/env python3
"""Pick-and-place: can OpenJev-4B pick the next action from a goal and a current situation?

Task: pick up the cube with the gripper and place it on the target. Phases, in order: open the gripper
if it is closed and empty, move to the cube, close the gripper on the cube, move the cube to the target,
open the gripper to release it; then the task is finished.

Every state has two sections, ``Goal:`` (the big picture, with or without the procedure) and
``Current situation:`` (gripper open / closed, holding or not, offsets to the cube and to the target,
written as the displacement the gripper must make, computed by the code). Eight situations are
generated, balanced over the phases, including traps: gripper closed but empty, gripper away from a
cube that is already on the target.

Modes:

- ``--mode explore`` (default): the first question only, "what next?", over every combination of
  goal wording x situation wording x question wording x option style. Summary ranks the combinations
  and gives the accuracy per phase, plus how often the model sends the gripper to the target without
  the cube.
- ``--mode chain``: one combination (exactly one value each for ``--goals``, ``--situations``,
  ``--questions`` and ``--labels``), then the movement
  chain of test_3d_distance.py (axis, sign, step size) toward the object named by the model's answer.
  Both objects' offsets are in the situation, so the chain has to read the right one.

Stages = number of axes with a non-zero offset (1, 2 or 3).

    .venv/bin/python tests/5.test_pick_place/test_pick_place.py --stages 1 --n 4                 # 4 cases per phase, all wordings
    .venv/bin/python tests/5.test_pick_place/test_pick_place.py --mode chain --stages 1 2 3 --n 5 --goals rules_first \\
        --situations affordance_v2 --questions next --labels described_pre --chain-context relevant  # final setup
"""

from __future__ import annotations

import argparse
import datetime
import itertools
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
STEP_SIZES = [5, 10, 20]
STEP_OPTIONS = {f"{v} cm": f"move {v} cm along the axis" for v in STEP_SIZES}

# --------------------------------------------------------------------------------------------
# Actions and phases
# --------------------------------------------------------------------------------------------
ACTIONS = {
    "open the gripper": "open the gripper fingers; the gripper holds nothing",
    "move toward the cube": "move the empty gripper toward the cube",
    "close the gripper on the cube": "close the gripper fingers to grasp the cube",
    "move toward the target": "move the gripper, holding the cube, toward the target",
    "release the cube": "open the gripper fingers to put the cube down on the target",
    "nothing, the task is finished": "the cube is on the target and the gripper holds nothing",
}
# name: (gripper open, holding the cube, gripper at the cube, cube on the target, expected action)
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

# --------------------------------------------------------------------------------------------
# Goal wordings
# --------------------------------------------------------------------------------------------
GOALS = {
    "goal": "Pick up the cube with the gripper and place it on the target.",
    "procedure": ("Pick up the cube with the gripper and place it on the target. Procedure, in this order: "
                  "1) if the gripper is closed and holds nothing, open the gripper; 2) move the empty gripper to the cube; "
                  "3) close the gripper on the cube; 4) move the cube to the target; 5) release the cube on the target. "
                  "The task is finished when the cube is on the target and the gripper holds nothing."),
    "rules": ("Pick up the cube with the gripper and place it on the target. Rules for the next action: "
              "if the cube is on the target and the gripper holds nothing, the task is finished. "
              "If the gripper is closed and holds nothing, open the gripper. "
              "If the gripper is open, holds nothing and is not at the cube, move toward the cube. "
              "If the gripper is open, holds nothing and is at the cube, close the gripper on the cube. "
              "If the gripper holds the cube and the cube is not on the target, move toward the target. "
              "If the gripper holds the cube and the cube is on the target, release the cube."),
    "rules_first": ("Pick up the cube with the gripper and place it on the target. Rules for the next action, checked in this order: "
                    "first, if the cube is on the target and the gripper holds nothing, the task is finished. "
                    "Second, if the gripper is closed and holds nothing, the only possible action is to open the gripper, "
                    "whatever its position: a closed empty gripper can neither grasp nor carry. "
                    "Then: if the gripper is open, holds nothing and is not at the cube, move toward the cube; "
                    "if the gripper is open, holds nothing and is at the cube, close the gripper on the cube; "
                    "if the gripper holds the cube and the cube is not on the target, move toward the target; "
                    "if the gripper holds the cube and the cube is on the target, release the cube."),
}

# --------------------------------------------------------------------------------------------
# Situation wordings
# --------------------------------------------------------------------------------------------
def disp(d):
    parts = [f"{abs(v)} cm in the {'+' if v > 0 else '-'}{a} direction" for a, v in zip(AXES, d) if v]
    return ", ".join(parts) if parts else "0 cm"


def situation_text(case, variant):
    g_open, holding, at_cube, on_target = case["open"], case["holding"], case["at_cube"], case["on_target"]
    if variant == "affordance_v2":
        # task-level facts first; the gripper-to-cube offset is not written as an order when the cube is already placed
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
    if variant == "affordance":
        if holding:
            s = ["The gripper is closed on the cube and holds it."]
        elif g_open:
            s = ["The gripper is open and holds nothing; its fingers are ready to close on the cube."]
        else:
            s = ["The gripper is closed and holds nothing: its fingers are shut on nothing, so it cannot grasp the cube until it opens."]
    else:
        s = [f"The gripper is {'open' if g_open else 'closed'} and {'holds the cube' if holding else 'holds nothing'}."]
    if holding:
        if on_target:
            s.append("The cube is on the target (0 cm to move).")
        else:
            s.append(f"To bring the cube to the target, the gripper must move {disp(case['d_target'])}.")
    else:
        if at_cube:
            s.append("The gripper is at the cube (0 cm to move to reach it).")
        else:
            s.append(f"To reach the cube, the gripper must move {disp(case['d_cube'])}.")
        if on_target:
            s.append("The cube is on the target.")
        else:
            s.append(f"The cube is not on the target: it would have to move {disp(case['d_target'])} to be on it.")
        if variant == "full" and not at_cube:
            s.append(f"To reach the target itself, the gripper must move {disp(case['d_gripper_target'])}.")
    if variant in ("predicates", "full"):
        s.append(f"Gripper at the cube: {'yes' if at_cube else 'no'}. Cube in the gripper: {'yes' if holding else 'no'}. "
                 f"Cube on the target: {'yes' if on_target else 'no'}.")
    return " ".join(s)


SITUATIONS = ["minimal", "predicates", "full", "affordance", "affordance_v2"]

QUESTIONS = {
    "next": "What should the robot do next?",
    "procedure": "Following the goal, what is the next action for the current situation?",
}
ACTIONS_PRE = {
    "open the gripper": "open the shut fingers of the empty gripper, so that it becomes able to grasp",
    "move toward the cube": "move the empty gripper toward the cube",
    "close the gripper on the cube": "close the open fingers on the cube to grasp it; only possible if the gripper is open and at the cube",
    "move toward the target": "move the gripper, holding the cube, toward the target",
    "release the cube": "open the fingers to put the cube down; only when the gripper holds the cube on the target",
    "nothing, the task is finished": "the cube is on the target and the gripper holds nothing",
}
LABELS = {"bare": {a: None for a in ACTIONS}, "described": dict(ACTIONS), "described_pre": ACTIONS_PRE}


def build_state(goal_key, case, situation_key):
    return f"Goal: {GOALS[goal_key]}\n\nCurrent situation: {situation_text(case, situation_key)}"


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------
def offsets(k, rng):
    """k non-zero axes, magnitudes 4..20, margin >= 2 cm between the two largest."""
    while True:
        axes = rng.sample(range(3), k)
        mags = rng.sample(range(4, 21), k)
        if k >= 2 and sorted(mags)[-1] - sorted(mags)[-2] < 2:
            continue
        d = [0, 0, 0]
        for a, m in zip(axes, mags):
            d[a] = rng.choice([-1, 1]) * m
        return tuple(d)


def make_cases(k, n_per_phase, seed):
    rng = random.Random(seed * 10 + k)
    cases = []
    for phase, (g_open, holding, at_cube, on_target, expected) in PHASES.items():
        for _ in range(n_per_phase):
            d_cube = (0, 0, 0) if at_cube else offsets(k, rng)
            d_target = (0, 0, 0) if on_target else offsets(k, rng)   # cube -> target (= gripper -> target when holding)
            d_gt = tuple(a + b for a, b in zip(d_cube, d_target))     # gripper -> target when not holding
            cases.append(dict(phase=phase, open=g_open, holding=holding, at_cube=at_cube, on_target=on_target,
                              expected=expected, d_cube=d_cube, d_target=d_target, d_gripper_target=d_gt))
    rng.shuffle(cases)
    return cases


def best_step(remaining):
    fits = [v for v in STEP_SIZES if v <= remaining]
    return max(fits) if fits else min(STEP_SIZES)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="explore", choices=["explore", "chain"])
    parser.add_argument("--stages", nargs="*", type=int, default=[1], choices=[1, 2, 3], help="number of non-zero axes")
    parser.add_argument("--n", type=int, default=4, help="cases per phase (8 phases)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goals", nargs="*", default=list(GOALS), choices=list(GOALS))
    parser.add_argument("--situations", nargs="*", default=SITUATIONS, choices=SITUATIONS)
    parser.add_argument("--questions", nargs="*", default=list(QUESTIONS), choices=list(QUESTIONS))
    parser.add_argument("--labels", nargs="*", default=list(LABELS), choices=list(LABELS))
    parser.add_argument("--chain-context", default="situation", choices=["situation", "full", "relevant"],
                        help="chain mode: state given to the movement questions: the whole situation, goal + situation, or only "
                             "the gripper status and the displacement toward the object named by the first answer")
    parser.add_argument("--model", default=ask_openjev.q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "chain":
        for name in ("goals", "situations", "questions", "labels"):
            if len(getattr(args, name)) != 1:
                parser.error(f"--mode chain needs exactly one value for --{name}")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_pick_place_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line); log_file.write(line + "\n"); log_file.flush()

    log(f"OpenJev-4B (4-bit) pick-and-place, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    engine, load_s = ask_openjev.load_engine(args.model, args.device)
    log(f"engine loaded in {load_s:.1f} s; warm-up {1000 * ask_openjev.ask(engine, 'warm-up', 'Is this a warm-up?', None, 'noul')['model_seconds']:.0f} ms")
    log("\nGoal wordings:")
    for k, v in GOALS.items():
        if k in args.goals: log(f"  [{k}] {v}")
    log("\nQuestion wordings:")
    for k, v in QUESTIONS.items():
        if k in args.questions: log(f"  [{k}] {v}")

    results = defaultdict(list)      # key -> list of (ok, p)
    to_target_no_cube = defaultdict(int)  # combo -> count of "move toward the target" while not holding
    step_lat = defaultdict(list)

    def ask_q1(state, q_key, l_key):
        t0 = time.perf_counter()
        ans = ask_openjev.ask(engine, state, QUESTIONS[q_key], LABELS[l_key], "choice")
        return ans, time.perf_counter() - t0

    def acc(rows):
        return 100 * sum(ok for ok, _ in rows) / len(rows)

    for stage in args.stages:
        cases = make_cases(stage, args.n, args.seed)
        log("\n" + "=" * 100 + f"\nstage {stage} ({stage} non-zero axis/axes): {len(cases)} cases, {args.n} per phase\n" + "=" * 100)
        combos = list(itertools.product(args.goals, args.situations, args.questions, args.labels))
        for i, case in enumerate(cases):
            log(f"\n[stage {stage}] case {i + 1}/{len(cases)} phase={case['phase']} expected={case['expected']!r} "
                f"gripper->cube={case['d_cube']} cube->target={case['d_target']}")
            if args.mode == "explore":
                for g_key, s_key, q_key, l_key in combos:
                    state = build_state(g_key, case, s_key)
                    if i == 0:
                        log(f"  --- state [{g_key}/{s_key}] ---\n" + "\n".join("  | " + ln for ln in state.splitlines()))
                    ans, dt = ask_q1(state, q_key, l_key)
                    ok = ans["selected"] == case["expected"]
                    combo = (g_key, s_key, q_key, l_key)
                    results[("q1", stage, combo)].append((ok, ans["probability"]))
                    results[("q1-phase", stage, combo, case["phase"])].append((ok, ans["probability"]))
                    if ans["selected"] == "move toward the target" and not case["holding"]:
                        to_target_no_cube[(stage, combo)] += 1
                    step_lat["q1"].append(dt)
                    top = ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:3])
                    log(f"  [{g_key:<9}/{s_key:<10}/{q_key:<9}/{l_key:<9}] got={ans['selected']!r:<32} p={ans['probability']:.3f} "
                        f"{'OK' if ok else 'WRONG'}  ({top})")
            else:
                g_key, s_key, q_key, l_key = args.goals[0], args.situations[0], args.questions[0], args.labels[0]
                state = build_state(g_key, case, s_key)
                log("  state:\n" + "\n".join("  | " + ln for ln in state.splitlines()))
                lat = {}
                ans, lat["q1 next action"] = ask_q1(state, q_key, l_key)
                ok1 = ans["selected"] == case["expected"]
                results[("chain", stage, "q1 next action")].append((ok1, ans["probability"]))
                results[("chain-phase", stage, case["phase"])].append((ok1, ans["probability"]))
                if ans["selected"] == "move toward the target" and not case["holding"]:
                    to_target_no_cube[(stage, "chain")] += 1
                top = ", ".join(f"{k}={v:.2f}" for k, v in sorted(ans["probabilities"].items(), key=lambda kv: -kv[1])[:3])
                log(f"  q1: got={ans['selected']!r:<32} p={ans['probability']:.3f} {'OK' if ok1 else 'WRONG'}  ({top})")
                end_to_end = ok1
                if ans["selected"] in ("move toward the cube", "move toward the target"):
                    ref = "cube" if ans["selected"] == "move toward the cube" else "target"
                    d = case["d_cube"] if ref == "cube" else case["d_target"]
                    if args.chain_context == "relevant":
                        status = ("The gripper is closed on the cube and holds it." if case["holding"]
                                  else "The gripper is open and holds nothing.")
                        goal_sentence = (f"To bring the cube to the target, the gripper must move {disp(d)}." if ref == "target"
                                         else f"To reach the cube, the gripper must move {disp(d)}.")
                        chain_state = f"{status} {goal_sentence}"
                    else:
                        chain_state = situation_text(case, s_key) if args.chain_context == "situation" else state
                    if all(v == 0 for v in d):
                        log(f"  movement toward the {ref} skipped: nothing to move (q1 was wrong)"); end_to_end = False
                    else:
                        axis_i = max(range(3), key=lambda k: abs(d[k])); exp_axis = AXES[axis_i]
                        # a. axis
                        t0 = time.perf_counter()
                        a = ask_openjev.ask(engine, chain_state, f"Along which axis does the gripper have the most to move toward the {ref}?",
                                            {x: f"the {x} axis" for x in AXES}, "choice")
                        lat["a axis"] = time.perf_counter() - t0
                        ok_a = a["selected"] == exp_axis
                        results[("chain", stage, f"a axis (toward the {ref})")].append((ok_a, a["probability"]))
                        log(f"  a axis toward the {ref}: expected={exp_axis} got={a['selected']} p={a['probability']:.3f} {'OK' if ok_a else 'WRONG'}")
                        ax = a["selected"]; ai = AXES.index(ax)
                        if d[ai] == 0:
                            log(f"  b/c skipped: no offset along {ax}"); end_to_end = False
                        else:
                            exp_sign = f"{'+' if d[ai] > 0 else '-'}{ax}"
                            t0 = time.perf_counter()
                            b = ask_openjev.ask(engine, chain_state, f"Along the {ax} axis, in which direction must the gripper move toward the {ref}?",
                                                {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"}, "choice")
                            lat["b sign"] = time.perf_counter() - t0
                            ok_b = b["selected"] == exp_sign
                            results[("chain", stage, "b sign")].append((ok_b, b["probability"]))
                            log(f"  b sign along {ax}: expected={exp_sign} got={b['selected']} p={b['probability']:.3f} {'OK' if ok_b else 'WRONG'}")
                            remaining = abs(d[ai]); exp_step = f"{best_step(remaining)} cm"
                            t0 = time.perf_counter()
                            c = ask_openjev.ask(engine, chain_state,
                                                f"The gripper moves along the {ax} axis in one step toward the {ref}. Which step size brings it as close "
                                                f"as possible to the {ref} without going past it?", STEP_OPTIONS, "choice")
                            lat["c step"] = time.perf_counter() - t0
                            ok_c = c["selected"] == exp_step
                            results[("chain", stage, "c step (no overshoot)")].append((ok_c, c["probability"]))
                            log(f"  c step along {ax} (remaining {remaining} cm): expected={exp_step} got={c['selected']} p={c['probability']:.3f} {'OK' if ok_c else 'WRONG'}")
                            end_to_end = end_to_end and ok_a and ok_b and ok_c
                results[("chain", stage, "end to end (q1 + movement)")].append((end_to_end, float("nan")))
                for k, v in lat.items(): step_lat[k].append(v)
                step_lat["total per case"].append(sum(lat.values()))

        # ---- stage summary ----
        if args.mode == "explore":
            log(f"\n--- stage {stage} summary: first question, ranked combinations ---")
            log(f"  {'goal':<10} {'situation':<11} {'question':<10} {'labels':<10} {'n':>4} {'accuracy':>9} {'mean p':>7} {'to target w/o cube':>18}")
            ranked = sorted(((k[2], v) for k, v in results.items() if k[0] == "q1" and k[1] == stage), key=lambda kv: -acc(kv[1]))
            for combo, rows in ranked:
                log(f"  {combo[0]:<10} {combo[1]:<11} {combo[2]:<10} {combo[3]:<10} {len(rows):>4} {acc(rows):>8.1f}% {statistics.mean(p for _, p in rows):>7.3f} "
                    f"{to_target_no_cube.get((stage, combo), 0):>18}")
            for pos, name in ((0, "goal"), (1, "situation"), (2, "question"), (3, "labels")):
                marg = defaultdict(list)
                for combo, rows in ranked: marg[combo[pos]].extend(rows)
                log(f"  by {name}: " + ", ".join(f"{m}={acc(r):.0f}%" for m, r in sorted(marg.items(), key=lambda kv: -acc(kv[1]))))
            best_combo = ranked[0][0]
            log(f"\n  per phase, best combination {best_combo}:")
            for phase in PHASES:
                rows = results.get(("q1-phase", stage, best_combo, phase), [])
                if rows:
                    log(f"    {phase:<22} expected={PHASES[phase][4]!r:<34} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
            log(f"\n  per phase, all combinations pooled:")
            for phase in PHASES:
                rows = [r for k, v in results.items() if k[0] == "q1-phase" and k[1] == stage and k[3] == phase for r in v]
                log(f"    {phase:<22} n={len(rows):>4} accuracy={acc(rows):6.1f}%")
        else:
            log(f"\n--- stage {stage} summary: chain ---")
            for k, rows in sorted(results.items()):
                if k[0] == "chain" and k[1] == stage:
                    ps = [p for _, p in rows if p == p]
                    log(f"  {k[2]:<36} n={len(rows):>3} accuracy={acc(rows):6.1f}%" + (f" mean p={statistics.mean(ps):.3f}" if ps else ""))
            log("  per phase (q1):")
            for phase in PHASES:
                rows = results.get(("chain-phase", stage, phase), [])
                if rows: log(f"    {phase:<22} n={len(rows):>3} accuracy={acc(rows):6.1f}% mean p={statistics.mean(p for _, p in rows):.3f}")
            log(f"  sent to the target without the cube: {to_target_no_cube.get((stage, 'chain'), 0)}")
            log("  latency per sub-question (end to end):")
            for step, lat in step_lat.items():
                ms = [1000 * x for x in lat]
                log(f"    {step:<20} n={len(ms):>3} mean={statistics.mean(ms):6.0f} ms median={statistics.median(ms):6.0f} ms")
            step_lat.clear()

    if args.mode == "explore" and step_lat.get("q1"):
        ms = [1000 * x for x in step_lat["q1"]]
        log(f"\nfirst-question latency: n={len(ms)} mean={statistics.mean(ms):.0f} ms median={statistics.median(ms):.0f} ms")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
