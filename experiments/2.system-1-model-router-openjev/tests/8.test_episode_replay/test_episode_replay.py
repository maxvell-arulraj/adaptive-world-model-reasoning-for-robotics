#!/usr/bin/env python3
"""Replay cycle 1 of a dataset episode through OpenJev: flat nine options against two levels, accuracy and latency.

Reads the records written by extract_episode.py. At every step in scope, the designs below are asked one after the
other on the same state, so that the latency comparison is paired step by step:

  flat         : one request, one question, the nine next-action options
  two_levels   : one request, two questions: gripper management (four actions + "it must move"), and where to move
                 (five moves); the second answer is used only when the first says the gripper must move
  two_requests : same two questions, the second in its own request, sent only when the first says it must move

When the decided action is a move, each design then sends the same movement request, built from the object that its
answer names: axes, sign and step for each of X and Y on a horizontal move, the step alone on a vertical move (the
phase fixes the axis and the sign). Movement answers are scored only where the next action is right.

    .venv/bin/python tests/8.test_episode_replay/test_episode_replay.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_episode import ACTIONS, STEP_SIZES, disp, expected_move  # noqa: E402

# ask_openjev.py and openjev_4bit.py are in the experiment folder, two levels above this file
sys.path.insert(0, str(HERE.parents[1]))

DESCRIPTIONS = {
    "open the gripper": "the gripper is closed and holds nothing: open its fingers so that it can grasp the cube",
    "move above the cube": "the gripper is empty and not directly above the cube: move it horizontally, keeping its height, until it is directly above the cube",
    "lower the gripper onto the cube": "the gripper is empty and directly above the cube: move it straight down until the cube is between its fingers",
    "close the gripper on the cube": "the cube is between the open fingers: close them to grasp it",
    "lift the cube": "the gripper holds the cube below the high position: move it straight up",
    "move above the target": "the gripper holds the cube high and is not above the target: move it horizontally, keeping its height, until it is above the target",
    "lower the cube onto the target": "the gripper holds the cube above the target: move it straight down until the cube rests on the table",
    "release the cube": "the cube is on the target and rests on the table: open the fingers to let go of it",
    "nothing, the task is finished": "the cube is on the target and the gripper holds nothing",
}
KEEP = "keep the gripper as it is, it must move"
GRIPPER_ACTIONS = ["open the gripper", "close the gripper on the cube", "release the cube", "nothing, the task is finished"]
MOVE_ACTIONS = ["move above the cube", "lower the gripper onto the cube", "lift the cube", "move above the target",
                "lower the cube onto the target"]
assert sorted(GRIPPER_ACTIONS + MOVE_ACTIONS) == sorted(ACTIONS) == sorted(DESCRIPTIONS)

FLAT_OPTIONS = {a: DESCRIPTIONS[a] for a in ACTIONS}
LEVEL1_OPTIONS = {a: DESCRIPTIONS[a] for a in GRIPPER_ACTIONS}
LEVEL1_OPTIONS[KEEP] = "no finger action is due; the gripper has to move before anything else"
LEVEL2_OPTIONS = {a: DESCRIPTIONS[a] for a in MOVE_ACTIONS}
Q_FLAT = {"type": "choice", "instructions": "What should the robot do next?", "criteria": FLAT_OPTIONS}
Q_LEVEL1 = {"type": "choice", "instructions": "What should the robot do with its gripper next?", "criteria": LEVEL1_OPTIONS}
Q_LEVEL2 = {"type": "choice", "instructions": "Where must the gripper move next?", "criteria": LEVEL2_OPTIONS}
DESIGNS = ("flat", "two_levels", "two_requests")

AXES_OPTIONS = {"X": "the X axis only", "Y": "the Y axis only", "XY": "the X and Y axes at once"}
STEP_OPTIONS = {f"{v} cm": f"move {v} cm along the axis" for v in STEP_SIZES}
PREAMBLE = "3-D Cartesian axes X, Y, Z, centimeters."
VERTICAL_REF = {"lower the gripper onto the cube": ("reach the cube", "the cube's position"),
                "lower the cube onto the target": ("set the cube down on the target", "the target's position"),
                "lift the cube": ("reach the high position", "the high position")}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def movement_request(action: str, rec: dict) -> tuple[dict | None, dict | None]:
    """(request body, expected move) of a move action; (None, None) when there is nothing to move."""
    move = expected_move(action, rec["cube_rel_gripper_cm"], rec["target_rel_gripper_cm"], rec["gripper_height_cm"])
    if move is None or move["axes"] is None:
        return None, None
    if move["axes"] == "Z":
        purpose, position = VERTICAL_REF[action]
        size = move["remaining_cm"]["Z"]
        state = f"{PREAMBLE} To {purpose}, the gripper must move {size} cm in the {move['signs']['Z']}Z direction."
        questions = {"step_Z": {"type": "choice", "criteria": STEP_OPTIONS, "instructions":
                                f"The gripper moves along the Z axis in one step toward {position}. Which step size "
                                f"brings it as close as possible without going past it?"}}
        return {"state": state, "questions": questions}, move
    obj = move["object"]
    d = rec["cube_rel_gripper_cm"] if obj == "cube" else rec["target_rel_gripper_cm"]
    state = f"{PREAMBLE} To be above the {obj}, the gripper must move {disp({'X': d[0], 'Y': d[1]})}."
    questions = {"axes": {"type": "choice", "criteria": AXES_OPTIONS, "instructions":
                          f"Along which axis or pair of axes does the gripper have the most to move to be above the {obj}? "
                          f"Use the pair whenever both axes have something to move; use a single axis only if it is the only one."}}
    for ax in "XY":
        questions[f"sign_{ax}"] = {"type": "choice", "criteria": {f"+{ax}": f"toward +{ax}", f"-{ax}": f"toward -{ax}"},
                                   "instructions": f"Along the {ax} axis, in which direction must the gripper move to be above the {obj}?"}
        questions[f"step_{ax}"] = {"type": "choice", "criteria": STEP_OPTIONS, "instructions":
                                   f"The gripper moves along the {ax} axis in one step toward the {obj}'s position. Which step "
                                   f"size brings it as close as possible without going past it?"}
    return {"state": state, "questions": questions}, move


def score_movement(answers: dict, move: dict) -> dict:
    """Per-item verdicts on the move expected for the right next action."""
    out = {"axes": None, "signs": [], "steps": []}
    if "axes" in answers:
        out["axes"] = answers["axes"]["choice"] == move["axes"]
    for ax in move["signs"]:
        if f"sign_{ax}" in answers:
            out["signs"].append(answers[f"sign_{ax}"]["choice"] == f"{move['signs'][ax]}{ax}")
        got = answers[f"step_{ax}"]["choice"]
        out["steps"].append({"axis": ax, "remaining": move["remaining_cm"][ax], "expected": move["steps_cm"][ax], "got": got,
                             "ok": got == f"{move['steps_cm'][ax]} cm"})
    out["all_right"] = out["axes"] is not False and all(out["signs"]) and all(s["ok"] for s in out["steps"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", nargs="+", type=Path, default=[HERE / "episode-42_steps.json"], help="outputs of extract_episode.py")
    parser.add_argument("--designs", nargs="+", default=["flat"], choices=DESIGNS)
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8, help="OpenJev branch_microbatch_size (engine default 8)")
    parser.add_argument("--model", default=None, help="Hugging Face id in the local cache, or a local artifact folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import ask_openjev

    episodes = [json.loads(p.read_text()) for p in args.records]
    records = [{**r, "episode": ep["episode"]} for ep in episodes for r in ep["records"] if r["in_scope"]]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (HERE / f"test_episode_replay_{stamp}.log").open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"OpenJev-4B (4-bit) replay of episodes {[ep['episode'] for ep in episodes]}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"{len(records)} steps in scope")
    log(f"goal: {episodes[0]['goal']}")
    kwargs = {"model": args.model} if args.model else {}
    engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode=args.execution_mode, **kwargs)
    engine.model.branch_microbatch_size = args.microbatch
    log(f"engine loaded in {load_s:.1f} s, execution {engine.execution_mode}, microbatch {args.microbatch}")

    def predict(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        result = engine.predict(body)
        return result, time.perf_counter() - t0

    def decide(design: str, state: str) -> dict:
        """Next-action decision of one design: answer, its probability, per-level answers, time, forward count."""
        if design == "flat":
            res, dt = predict({"state": state, "questions": {"q": Q_FLAT}})
            a = res["answers"]["q"]
            return {"action": a["choice"], "p": a["probabilities"][a["choice"]], "probabilities": {"q": a["probabilities"]},
                    "seconds": dt, "tokens": res["usage"]["executed_input_tokens"]}
        if design == "two_levels":
            res, dt = predict({"state": state, "questions": {"q1": Q_LEVEL1, "q2": Q_LEVEL2}})
            a1, a2 = res["answers"]["q1"], res["answers"]["q2"]
            tokens = res["usage"]["executed_input_tokens"]
        else:
            res, dt = predict({"state": state, "questions": {"q1": Q_LEVEL1}})
            a1, a2 = res["answers"]["q1"], None
            tokens = res["usage"]["executed_input_tokens"]
            if a1["choice"] == KEEP:
                res2, dt2 = predict({"state": state, "questions": {"q2": Q_LEVEL2}})
                a2 = res2["answers"]["q2"]
                dt += dt2
                tokens += res2["usage"]["executed_input_tokens"]
        probs = {"q1": a1["probabilities"]}
        if a2 is not None:
            probs["q2"] = a2["probabilities"]
        if a1["choice"] == KEEP:
            action, p = a2["choice"], a1["probabilities"][KEEP] * a2["probabilities"][a2["choice"]]
        else:
            action, p = a1["choice"], a1["probabilities"][a1["choice"]]
        return {"action": action, "p": p, "probabilities": probs, "level1": a1["choice"],
                "level2": a2["choice"] if a2 else None, "seconds": dt, "tokens": tokens}

    # warm-up: the first calls of each code path are slower and would count against the design asked first
    warm_state = records[0]["state_text"]
    t0 = time.perf_counter()
    for _ in range(3):
        for design in args.designs:
            decide(design, warm_state)
        predict(movement_request("move above the cube", records[0])[0])
        predict(movement_request("lower the gripper onto the cube", records[0])[0])
    log(f"warm-up {time.perf_counter() - t0:.1f} s")

    rows = {d: [] for d in args.designs}
    log("\n" + "=" * 100 + "\nper step: design, answer, probability, ms next action + ms movement, movement verdict\n" + "=" * 100)
    for rec in records:
        phase = rec["phase"]
        log(f"\n[episode {rec['episode']} step {rec['step']}] expected={phase!r} fingers={rec['fingers']} cube={rec['cube_rel_gripper_cm']} target={rec['target_rel_gripper_cm']}")
        if rec is records[0]:
            log("  state:\n" + "\n".join("  | " + ln for ln in rec["state_text"].splitlines()))
        for design in args.designs:
            d = decide(design, rec["state_text"])
            row = {"episode": rec["episode"], "step": rec["step"], "phase": phase, "transitional": rec["transitional"], "ok": d["action"] == phase, **d,
                   "movement_seconds": 0.0, "movement": None, "movement_answers": None}
            if d["action"] in MOVE_ACTIONS:
                body, move = movement_request(d["action"], rec)
                if body is not None:
                    res, dt = predict(body)
                    row["movement_seconds"] = dt
                    row["movement_answers"] = {k: {"choice": v["choice"], "probabilities": v["probabilities"]} for k, v in res["answers"].items()}
                    if row["ok"]:
                        row["movement"] = score_movement(res["answers"], move)
            row["step_seconds"] = row["seconds"] + row["movement_seconds"]
            levels = f" [l1={d['level1']!r} l2={d['level2']!r}]" if design != "flat" else ""
            verdict = ""
            if row["movement"] is not None:
                m = row["movement"]
                answers = row["movement_answers"]
                verdict = " | move " + ("OK" if m["all_right"] else "WRONG") + " " + " ".join(f"{k}={v['choice']}" for k, v in answers.items())
            log(f"  {design:<13} {'OK   ' if row['ok'] else 'WRONG'} {d['action']!r} p={d['p']:.3f}{levels} "
                f"{1000 * d['seconds']:.0f}+{1000 * row['movement_seconds']:.0f} ms{verdict}")
            rows[design].append(row)

    # ---- summary ------------------------------------------------------------------------------
    def acc(items) -> str:
        items = list(items)
        return f"{100 * sum(items) / len(items):5.1f}% ({sum(items)}/{len(items)})" if items else "-"

    def ms(values) -> str:
        values = list(values)
        if not values:
            return "-"
        return (f"mean {1000 * statistics.mean(values):5.0f}  median {1000 * statistics.median(values):5.0f}  "
                f"p95 {1000 * percentile(values, 0.95):5.0f}  max {1000 * max(values):5.0f}")

    log("\n--- summary: next action ---")
    for design, rs in rows.items():
        log(f"\n{design}: accuracy {acc(r['ok'] for r in rs)}; steady steps {acc(r['ok'] for r in rs if not r['transitional'])}; "
            f"transitional steps {acc(r['ok'] for r in rs if r['transitional'])}")
        right, wrong = [r["p"] for r in rs if r["ok"]], [r["p"] for r in rs if not r["ok"]]
        log(f"  probability of the decision: right mean {statistics.mean(right) if right else 0:.3f} min {min(right) if right else 0:.3f}; "
            + (f"wrong mean {statistics.mean(wrong):.3f} max {max(wrong):.3f}" if wrong else "no wrong answer"))
        for phase in ACTIONS:
            group = [r for r in rs if r["phase"] == phase]
            if group:
                bad = [r for r in group if not r["ok"]]
                detail = "; ".join(f"{r['episode']}:{r['step']}->{r['action']!r} p={r['p']:.2f}" for r in bad)
                log(f"  {phase:<32} {acc(r['ok'] for r in group):<18} mean p {statistics.mean(r['p'] for r in group):.3f}  {detail}")
        if design != "flat":
            log(f"  level 1 alone: {acc((r['level1'] == r['phase']) if r['phase'] in GRIPPER_ACTIONS else (r['level1'] == KEEP) for r in rs)}")

    log("\n--- summary: movement, where the next action is right ---")
    for design, rs in rows.items():
        scored = [r["movement"] for r in rs if r["movement"] is not None]
        horizontal = [m for m in scored if m["axes"] is not None]
        steps = [s for m in scored for s in m["steps"]]
        log(f"{design}: moves entirely right {acc(m['all_right'] for m in scored)}; axes {acc(m['axes'] for m in horizontal)}; "
            f"signs {acc(s for m in horizontal for s in m['signs'])}; steps {acc(s['ok'] for s in steps)}")
        by_expected = {}
        for s in steps:
            by_expected.setdefault(s["expected"], []).append(s)
        for expected in sorted(by_expected):
            group = by_expected[expected]
            misses = ", ".join(f"{s['axis']} {s['remaining']} cm->{s['got']}" for s in group if not s["ok"])
            log(f"  expected step {expected:>2} cm: {acc(s['ok'] for s in group):<18} {misses}")

    log("\n--- summary: latency in ms, end to end, one line per request group ---")
    for design, rs in rows.items():
        log(f"{design}:")
        log(f"  next action            {ms(r['seconds'] for r in rs)}  mean executed tokens {statistics.mean(r['tokens'] for r in rs):.0f}")
        log(f"  movement, horizontal   {ms(r['movement_seconds'] for r in rs if r['movement_answers'] and 'axes' in r['movement_answers'])}")
        log(f"  movement, vertical     {ms(r['movement_seconds'] for r in rs if r['movement_answers'] and 'axes' not in r['movement_answers'])}")
        log(f"  whole step             {ms(r['step_seconds'] for r in rs)}")
    if "flat" in rows:
        for design in rows:
            if design != "flat":
                diffs = [b["seconds"] - a["seconds"] for a, b in zip(rows["flat"], rows[design])]
                log(f"paired next-action difference {design} minus flat: mean {1000 * statistics.mean(diffs):+.0f} ms, median {1000 * statistics.median(diffs):+.0f} ms")

    results = HERE / f"test_episode_replay_{stamp}.json"
    results.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "rows": rows}, indent=1))
    log(f"\nper-step probabilities written to {results.name}")
    log_file.close()


if __name__ == "__main__":
    main()
