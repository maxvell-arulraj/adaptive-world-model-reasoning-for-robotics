"""Tabulate the runs of test 11: the ladder of test 9 against the new step options, scene by scene.

Prints one paired table per setup, the totals, and the router's step answers by remaining distance.

    python3 compare_runs.py        (from the test 11 folder; standard library only)
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUPS = {1: HERE / "1.classic_episode_setup" / "runs", 2: HERE / "2.extended_episode_setup" / "runs"}
LADDERS = {"ladder-1-2-5-10-20": "1, 2, 5, 10, 20", "ladder-0.5-1-2": "0.5, 1, 2"}
BANDS = [("under 1", 0, 1), ("1 to 2", 1, 2), ("2 to 5", 2, 5), ("5 to 10", 5, 10), ("10 or more", 10, 1e9)]


def load_runs(setup: int) -> dict:
    """{(scene, policy, ladder): run JSON}, the latest run of each."""
    runs = {}
    for folder in LADDERS:
        for p in sorted((SETUPS[setup] / folder).glob("*/*.json")):
            _, scene, policy = p.parent.name.split("_", 2)
            runs[(scene, policy, folder)] = json.loads(p.read_text())
    return runs


def step_scores(run: dict) -> list[dict]:
    out = []
    for e in run["states"]:
        score = e.get("router", {}).get("movement_score")
        if score:
            out += score["steps"]
    return out


def got_cm(item: dict) -> float:
    return float(item["got"].split()[0])


def row(scene: str, policy: str, folder: str, run: dict, setup: int) -> str:
    s = run["summary"]
    outcome = "finished" if s.get("task_finished") else s.get("stop_reason")
    dist = str(s["final_cube_to_target_cm"]) if setup == 1 else f"{s['final_cube_1_to_target_cm']} / {s['final_cube_2_to_stack_cm']}"
    if policy == "rules":
        return f"| {scene} | {policy} | {LADDERS[folder]} | {outcome} | {s['steps']} | {dist} | - | - | - | - |"
    na, mv = s["next_action_agrees_with_rules"], s["movement_agrees_with_rules"]
    items = step_scores(run)
    over = sum(got_cm(i) > i["remaining"] for i in items)
    short = sum(got_cm(i) < i["expected"] for i in items)
    return (f"| {scene} | {policy} | {LADDERS[folder]} | {outcome} | {s['steps']} | {dist} | {na['right']} / {na['n']} | "
            f"{mv['right']} / {mv['n']} | {short} | {over} |")


def main() -> None:
    for setup in (1, 2):
        runs = load_runs(setup)
        dist = "Final cube to target, cm" if setup == 1 else "Final cube 1 to target / cube 2 to stack, cm"
        print(f"\n### Setup {setup}\n")
        print(f"| Scene | Policy | Step options, cm | Outcome | Steps | {dist} | Next action right | Moves entirely right | Short steps | Overshoots |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted(runs, key=lambda k: (k[1] != "rules", k[0], list(LADDERS).index(k[2]))):
            print(row(*key, runs[key], setup))
        print(f"\nTotals of setup {setup}, router:\n")
        print("| Step options, cm | Runs | Finished | Steps, median | Next action right | Moves entirely right | Step answers right | Short | Overshoots | Next action, ms | Per step, ms |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for folder in LADDERS:
            rs = [r for (sc, pol, f), r in runs.items() if pol == "openjev" and f == folder]
            if not rs:
                continue
            items = [i for r in rs for i in step_scores(r)]
            sums = [r["summary"] for r in rs]
            na = [sum(s["next_action_agrees_with_rules"][k] for s in sums) for k in ("right", "n")]
            mv = [sum(s["movement_agrees_with_rules"][k] for s in sums) for k in ("right", "n")]
            ms = statistics.mean(s["next_action_ms"]["mean"] for s in sums)
            print(f"| {LADDERS[folder]} | {len(rs)} | {sum(bool(s.get('task_finished')) for s in sums)} | {statistics.median(s['steps'] for s in sums)} | "
                  f"{na[0]} / {na[1]} | {mv[0]} / {mv[1]} | {sum(i['ok'] for i in items)} / {len(items)} | {sum(got_cm(i) < i['expected'] for i in items)} | "
                  f"{sum(got_cm(i) > i['remaining'] for i in items)} | {ms:.0f} | {statistics.mean(s['step_ms_mean'] for s in sums):.0f} |")
    print("\n### Step answers of the router by remaining distance, both setups\n")
    table = {f: defaultdict(Counter) for f in LADDERS}
    for setup in (1, 2):
        for (scene, policy, folder), run in load_runs(setup).items():
            if policy != "openjev":
                continue
            for i in step_scores(run):
                band = next(b[0] for b in BANDS if b[1] <= i["remaining"] < b[2])
                table[folder][band][i["got"]] += 1
                table[folder][band]["right"] += bool(i["ok"])
    print("| Step options, cm | Remaining, cm | Answers | Right | Answer counts |\n|---|---|---|---|---|")
    for folder in LADDERS:
        for band, _, _ in BANDS:
            c = table[folder][band]
            n = sum(v for k, v in c.items() if k != "right")
            if n:
                counts = ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: kv[0]) if k != "right")
                print(f"| {LADDERS[folder]} | {band} | {n} | {100 * c['right'] / n:.1f} % | {counts} |")


if __name__ == "__main__":
    main()
