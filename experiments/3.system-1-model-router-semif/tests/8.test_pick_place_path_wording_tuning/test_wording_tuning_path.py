#!/usr/bin/env python3
"""Rewording of the movement questions of test 7 to get the best out of SemIf.

Asks the movement questions of test 7 (axes, sign and step) on the moves that test 7 keeps, those with a pair margin above
2 cm, under the wordings of test_pick_place_path.py and three ways to write the displacement in the state. The next action and
the escalation rule are not concerned: they already work and stay as in test 7. Every wording is one fixed text with the same
options for all the cases: only the axis and the object are filled in.

A router sends one state to all its questions, so one wording per question is chosen within each state style, on the moves of
test 7 (seed 0), a tie keeping the earlier wording. These choices are then scored on other moves, drawn with another seed, seen
by no wording during the selection. The kept setup then runs through test_pick_place_path.py, for the comparison with OpenJev.

    .venv/bin/python tests/8.test_pick_place_path_wording_tuning/test_wording_tuning_path.py
"""

from __future__ import annotations

import argparse
import datetime
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

# test_pick_place_path.py holds the cases, the wordings and the ground truth; it also makes ask_semif.py importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "7.test_pick_place_path"))
import test_pick_place_path as base

ask_semif = base.ask_semif
PHASES = ["open_far", "holding_far"]
MARGIN_RULE_CM = 2
HOLDOUT_SEED = 1
HOLDOUT_N = 60


def kept_moves(seed, n):
    """(object, displacement) of the moves that the margin rule of test 7 does not send to the path computer."""
    moves = []
    for case in base.make_cases(n, seed, 0.5, PHASES):
        ref, d = ("target", case["d_target"]) if case["holding"] else ("cube", case["d_cube"])
        if base.margins(d)[1] > MARGIN_RULE_CM:
            moves.append((ref, d))
    return moves


def score(engine, kind, wording, style, moves):
    """Success of one question kind: ``axes``, ``sign`` or ``step``. Sign and step are asked on the three axes."""
    ok, n, lat, answers = 0, 0, [], Counter()
    for ref, d in moves:
        state = base.chain_state_of(ref, d, style)
        if kind == "axes":
            question, options = base.AXES_WORDINGS[wording]
            asked = [(question.format(ref=ref), options, base.best_axis_sets(d))]
        elif kind == "sign":
            asked = [(*base.SIGN_WORDINGS[wording](ax, ref), {f"{'+' if d[i] > 0 else '-'}{ax}"}) for i, ax in enumerate(base.AXES)]
        else:
            asked = [(*base.STEP_WORDINGS[wording](ax, ref), {f"{base.best_step(abs(d[i]))} cm"}) for i, ax in enumerate(base.AXES)]
        for question, options, expected in asked:
            t0 = time.perf_counter()
            ans = ask_semif.ask(engine, state, question, options)
            lat.append(1000 * (time.perf_counter() - t0))
            ok += ans["selected"] in expected
            n += 1
            answers[ans["selected"].lstrip("+-") if kind == "sign" else ans["selected"]] += 1
    return {"ok": ok, "n": n, "acc": 100 * ok / n, "ms": statistics.mean(lat), "answers": answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--styles", nargs="*", default=list(base.CHAIN_STYLES), choices=list(base.CHAIN_STYLES), help="state styles to sweep")
    parser.add_argument("--model", default=ask_semif.q.HF_REPO_ID)
    parser.add_argument("--revision", default=ask_semif.q.REVISION)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_wording_tuning_path_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line, flush=True); log_file.write(line + "\n"); log_file.flush()

    log(f"SemIf Qwen3.5-4B (4-bit) wording tuning of the movement questions of test 7, {datetime.datetime.now().isoformat(timespec='seconds')}")
    engine, load_s = ask_semif.load_engine(args.model, args.device, "direct", args.revision)
    warm = ask_semif.ask(engine, "warm-up", "Is this a warm-up?", None, "noul")
    log(f"engine loaded in {load_s:.1f} s, kernels {engine.metadata['kernels']}; warm-up {1000 * warm['model_seconds']:.0f} ms")
    tune, holdout = kept_moves(0, 30), kept_moves(HOLDOUT_SEED, HOLDOUT_N)
    log(f"moves: {len(tune)} of test 7 (seed 0), {len(holdout)} hold-out (seed {HOLDOUT_SEED})")
    for name, (question, options) in base.AXES_WORDINGS.items():
        log(f"  axes {name}: {question} {options}")
    for kind, wordings in (("sign", base.SIGN_WORDINGS), ("step", base.STEP_WORDINGS)):
        for name, wording in wordings.items():
            log(f"  {kind} {name}: {wording('X', 'cube')}")
    kinds = {"axes": base.AXES_WORDINGS, "sign": base.SIGN_WORDINGS, "step": base.STEP_WORDINGS}

    final = {}
    for style in args.styles:
        log("\n" + "=" * 100 + f"\nstate style {style}: {base.chain_state_of('cube', (-10, 19, -11), style)}\n" + "=" * 100)
        chosen = {}
        for kind, wordings in kinds.items():
            rows = {}
            for name in wordings:
                rows[name] = score(engine, kind, name, style, tune)
                log(f"  {kind:<5} {name:<12} n={rows[name]['n']:>3} accuracy={rows[name]['acc']:6.1f}% {rows[name]['ms']:5.0f} ms  answers {dict(rows[name]['answers'].most_common(6))}")
            chosen[kind] = max(rows, key=lambda name: rows[name]["ok"])
            chosen[kind + "_row"] = rows[chosen[kind]]
        log("  hold-out:")
        row = {}
        for kind in kinds:
            row[kind] = score(engine, kind, chosen[kind], style, holdout)
            log(f"    {kind:<5} {chosen[kind]:<12} n={row[kind]['n']:>3} accuracy={row[kind]['acc']:6.1f}% {row[kind]['ms']:5.0f} ms  answers {dict(row[kind]['answers'].most_common(6))}")
        final[style] = (chosen, row)

    log("\n" + "=" * 100 + "\nSUMMARY: moves of test 7 / hold-out\n" + "=" * 100)
    for style, (chosen, row) in final.items():
        cells = "  ".join(f"{kind} {chosen[kind]} {chosen[kind + '_row']['acc']:.1f} / {row[kind]['acc']:.1f}%" for kind in kinds)
        log(f"  {style:<12} {cells}")
    log(f"\nlog saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
