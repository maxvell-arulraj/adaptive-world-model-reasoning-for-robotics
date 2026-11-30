#!/usr/bin/env python3
"""Wording tests of the flat next-action question on the extracted records, one change at a time.

The variants are defined against the first draft, so the records must come from
``extract_episode.py --wording first_draft``. The winner, combo_directly_words, is now the default wording of
extract_episode.py and test_episode_replay.py. Each variant changes the goal, the situation or the options; every step in scope is asked again, so that a change
that repairs one phase and breaks another shows up. Only the next action is asked here, with no movement request.

Out-of-scope steps whose expected action is "open the gripper" or "nothing, the task is finished" form a separate
check group, since those two options are almost never the right answer in cycle 1.

    .venv/bin/python tests/8.test_episode_replay/test_wording_flat.py --records <first-draft episode 42 records>
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_episode import ACTIONS  # noqa: E402
from test_episode_replay import FLAT_OPTIONS, Q_FLAT  # noqa: E402

sys.path.insert(0, str(HERE.parents[1]))

Sub = tuple[str, str]
# ---- goal fragments ------------------------------------------------------------------------
G_FINISHED = "First, if the cube is on the target and the gripper holds nothing, the task is finished."
G_LOW = "if the gripper is not high, lift the cube straight up"
G_ABOVE = "if the gripper is above the cube, lower the gripper onto the cube; otherwise move the gripper above the cube, keeping its height."


def height_words(rec, text):
    text = text.replace("above the table, at table level.", "above the table, not high.")
    text = text.replace("above the table, a low position.", "above the table, not high.")
    return text.replace("above the table, a high position.", "above the table, high.")


def too_low(rec, text):
    if rec["fingers"] == "holding" and rec["height_state"] != "high" and rec["target_rel_gripper_state"] != "above_target":
        text = re.sub(r"(above the table, [^.]*\.)", r"\1 It is too low to carry the cube: it must be lifted first.", text, count=1)
    return text


def too_low_no_path(rec, text):
    if rec["fingers"] == "holding" and rec["height_state"] != "high" and rec["target_rel_gripper_state"] != "above_target":
        text = re.sub(r" To be above the target, [^.]*\.", "", too_low(rec, text))
    return text


def no_cube_clause(rec, text):
    return re.sub(r"; the cube is [^.]* the gripper\.", ".", text)


def not_above(rec, text):
    return text.replace("To be above the cube, the gripper must move", "The gripper is not above the cube: to be above it, it must move")


def directly(rec, text):
    text = text.replace("To be above the cube, the gripper must move", "The gripper is not directly above the cube: to be directly above it, it must move")
    return text.replace("The gripper is above the cube,", "The gripper is directly above the cube,")


def over(rec, text):
    text = text.replace("To be above the cube, the gripper must move", "To be over the cube, the gripper must move")
    return text.replace("The gripper is above the cube,", "The gripper is over the cube,")


def fully_open(rec, text):
    text = text.replace("The gripper is open and holds nothing;", "The gripper is fully open and holds nothing;")
    return text.replace("The gripper is opening its fingers and no longer holds the cube.",
                        "The gripper is opening its fingers, not fully open yet, and no longer holds the cube.")


RELEASE_DESC = {"release the cube": "the cube is on the target and rests on the table and the fingers are not fully open: keep opening them",
                "nothing, the task is finished": "the cube is on the target and the gripper is fully open and holds nothing"}

GOAL_DIRECTLY = (G_ABOVE, "if the gripper is directly above the cube, lower the gripper onto the cube; otherwise move the gripper directly above the cube, keeping its height.")
GOAL_FULLY_OPEN = (G_FINISHED, "First, if the cube is on the target and the gripper is fully open and holds nothing, the task is finished.")
DIRECTLY_DESC = {"lower the gripper onto the cube": "the gripper is empty and directly above the cube: move it straight down until the cube is between its fingers",
                 "move above the cube": "the gripper is empty and not directly above the cube: move it horizontally, keeping its height, until it is directly above the cube"}

FIRST_DRAFT_DESC = {"lower the gripper onto the cube": "the gripper is empty and above the cube: move it straight down until the cube is between its fingers",
                    "move above the cube": "the gripper is empty and not above the cube: move it horizontally, keeping its height, until it is above the cube"}

VARIANTS: dict[str, dict] = {
    "base": {},
    # lift
    "lift_goal": {"goal": [(G_LOW, "if the gripper is less than 10 cm above the table, lift the cube straight up")]},
    "lift_word": {"situation": [height_words]},
    "lift_too_low": {"situation": [too_low]},
    "lift_too_low_no_path": {"situation": [too_low_no_path]},
    # move above the cube
    "move_no_clause": {"situation": [no_cube_clause]},
    "move_not_above": {"situation": [not_above]},
    "move_not_above_no_clause": {"situation": [not_above, no_cube_clause]},
    "move_directly": {"situation": [directly],
                      "goal": [(G_ABOVE, "if the gripper is directly above the cube, lower the gripper onto the cube; otherwise move the gripper directly above the cube, keeping its height.")],
                      "descriptions": {"lower the gripper onto the cube": "the gripper is empty and directly above the cube: move it straight down until the cube is between its fingers",
                                       "move above the cube": "the gripper is empty and not directly above the cube: move it horizontally, keeping its height, until it is directly above the cube"}},
    "move_over": {"situation": [over],
                  "goal": [(G_ABOVE, "if the gripper is over the cube, lower the gripper onto the cube; otherwise move the gripper over the cube, keeping its height.")],
                  "rename": {"move above the cube": "move over the cube"},
                  "descriptions": {"lower the gripper onto the cube": "the gripper is empty and over the cube: move it straight down until the cube is between its fingers",
                                   "move above the cube": "the gripper is empty and not over the cube: move it horizontally, keeping its height, until it is over the cube"}},
    # release
    "release_goal": {"situation": [fully_open],
                     "goal": [(G_FINISHED, "First, if the cube is on the target and the gripper is fully open and holds nothing, the task is finished.")]},
    # combinations of the single changes that worked
    "combo_directly": {"situation": [too_low_no_path, directly, fully_open], "goal": [GOAL_DIRECTLY, GOAL_FULLY_OPEN], "descriptions": DIRECTLY_DESC},
    "combo_directly_no_clause": {"situation": [too_low_no_path, directly, no_cube_clause, fully_open], "goal": [GOAL_DIRECTLY, GOAL_FULLY_OPEN], "descriptions": DIRECTLY_DESC},
    "combo_not_above_no_clause": {"situation": [too_low_no_path, not_above, no_cube_clause, fully_open], "goal": [GOAL_FULLY_OPEN]},
    "combo_directly_words": {"situation": [too_low_no_path, height_words, directly, fully_open], "goal": [GOAL_DIRECTLY, GOAL_FULLY_OPEN], "descriptions": DIRECTLY_DESC},
    "release_goal_desc": {"situation": [fully_open], "descriptions": RELEASE_DESC,
                          "goal": [(G_FINISHED, "First, if the cube is on the target and the gripper is fully open and holds nothing, the task is finished.")]},
}


def build(variant: dict, goal: str, rec: dict) -> tuple[str, dict, dict]:
    """(state text, options, displayed name -> action) of one record under one variant."""
    for old, new in variant.get("goal", []):
        assert goal.count(old) == 1, old
        goal = goal.replace(old, new)
    situation = rec["situation"]
    for fn in variant.get("situation", []):
        situation = fn(rec, situation)
    options, names = {}, {}
    for action, description in FLAT_OPTIONS.items():
        shown = variant.get("rename", {}).get(action, action)
        options[shown] = variant.get("descriptions", {}).get(action, FIRST_DRAFT_DESC.get(action, description))
        names[shown] = action
    return f"Goal: {goal}\n\nCurrent situation: {situation}", options, names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", nargs="+", type=Path, required=True, help="records extracted with --wording first_draft")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--microbatch", type=int, default=16, help="OpenJev branch_microbatch_size; 8 and 16 gave the same decisions")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import ask_openjev

    episodes = [json.loads(p.read_text()) for p in args.records]
    if any(ep.get("wording", "first_draft") != "first_draft" for ep in episodes):
        parser.error("the variants need records extracted with --wording first_draft")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (HERE / f"test_wording_flat_{stamp}.log").open("w")

    def log(line=""):
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    scope, extra = [], []
    for ep in episodes:
        cycle_2 = [r["step"] for r in ep["records"] if r["cycle"] == 2]
        for r in ep["records"]:
            r["cycle_start"] = cycle_2[0] if cycle_2 else 0
            if r["in_scope"]:
                scope.append((ep, r))
            elif r["phase"] in ("open the gripper", "nothing, the task is finished") and r["cycle"] == 2 and r["step"] <= r["cycle_start"] + 15:
                extra.append((ep, r))
    log(f"wording tests, {datetime.datetime.now().isoformat(timespec='seconds')}; args: {vars(args)}")
    log(f"episodes {[ep['episode'] for ep in episodes]}: {len(scope)} steps in scope, {len(extra)} steps in the check group")
    engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode="shared_prefix")
    engine.model.branch_microbatch_size = args.microbatch
    log(f"engine loaded in {load_s:.1f} s, microbatch {args.microbatch}")

    def ask(variant, ep, rec):
        state, options, names = build(variant, ep["goal"], rec)
        question = {**Q_FLAT, "criteria": options}
        t0 = time.perf_counter()
        answer = engine.predict({"state": state, "questions": {"q": question}})["answers"]["q"]
        probs = {names[k]: v for k, v in answer["probabilities"].items()}
        return names[answer["choice"]], probs, time.perf_counter() - t0

    ask(VARIANTS["base"], *scope[0])  # warm-up
    table = {}
    for name in args.variants:
        variant = VARIANTS[name]
        log("\n" + "=" * 100 + f"\nvariant {name}\n" + "=" * 100)
        sample = build(variant, episodes[0]["goal"], episodes[0]["records"][0])
        log(f"  goal and step 0: {sample[0]}")
        rows, seconds = [], []
        for ep, rec in scope:
            action, probs, dt = ask(variant, ep, rec)
            seconds.append(dt)
            rows.append({"episode": ep["episode"], "step": rec["step"], "phase": rec["phase"], "got": action, "p": probs[action],
                         "p_expected": probs[rec["phase"]], "ok": action == rec["phase"]})
        checks = []
        for ep, rec in extra:
            action, probs, _ = ask(variant, ep, rec)
            checks.append({"phase": rec["phase"], "got": action, "ok": action == rec["phase"]})
        per_phase = {}
        for action in ACTIONS:
            group = [r for r in rows if r["phase"] == action]
            if group:
                per_phase[action] = (sum(r["ok"] for r in group), len(group))
                bad = {}
                for r in group:
                    if not r["ok"]:
                        bad.setdefault(r["got"], []).append(r)
                detail = "; ".join(f"{k!r} x{len(v)} p {min(x['p'] for x in v):.2f}-{max(x['p'] for x in v):.2f}" for k, v in bad.items())
                log(f"  {action:<32} {per_phase[action][0]:>3}/{per_phase[action][1]:<3} expected p {statistics.mean(r['p_expected'] for r in group):.2f}  {detail}")
        total = sum(r["ok"] for r in rows)
        wrong = [r for r in rows if not r["ok"]]
        log(f"  accuracy {100 * total / len(rows):.1f}% ({total}/{len(rows)}); median {1000 * statistics.median(seconds):.0f} ms; "
            f"wrong answers with p >= 0.8: {sum(r['p'] >= 0.8 for r in wrong)}/{len(wrong)}; "
            f"check group {sum(c['ok'] for c in checks)}/{len(checks)}")
        log("  wrong steps: " + ", ".join(f"{r['episode']}:{r['step']}" for r in wrong))
        table[name] = (total, len(rows), per_phase, sum(c["ok"] for c in checks), len(checks))

    log("\n--- summary, right answers per phase ---")
    short = {"move above the cube": "mvCube", "lower the gripper onto the cube": "lowG", "close the gripper on the cube": "close", "lift the cube": "lift",
             "move above the target": "mvTarg", "lower the cube onto the target": "lowC", "release the cube": "rel", "open the gripper": "open"}
    log(f"{'variant':<26} {'total':>10} " + " ".join(f"{v:>7}" for v in short.values()) + "   check")
    for name, (total, n, per_phase, c_ok, c_n) in table.items():
        cells = " ".join(f"{per_phase[a][0]}/{per_phase[a][1]:<3}".rjust(7) if a in per_phase else "      -" for a in short)
        log(f"{name:<26} {total:>4}/{n:<5} {cells}   {c_ok}/{c_n}")
    log_file.close()


if __name__ == "__main__":
    main()
