"""Tabulate the runs of test 12 against the runs of test 11, scene by scene.

Sources: the test 11 runs with the options of test 9 (1, 2, 5, 10, 20 cm) and with the options 0.5, 1, 2 cm, then every
variant folder of test 12 (runs/wording-<variant>). Prints the steps per scene for every source, the details of the
test 12 runs, the router totals, the router's step answers by remaining distance and the stack checks of setup 2.

    python3 compare_runs.py        (from the test 12 folder; standard library only)
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST11 = HERE.parent / "11.test_step_options"
SETUP_DIRS = {1: "1.classic_episode_setup", 2: "2.extended_episode_setup"}
BANDS = [("under 1", 0, 1), ("1 to 2", 1, 2), ("2 to 5", 2, 5), ("5 to 10", 5, 10), ("10 or more", 10, 1e9)]


def sources() -> list[tuple[str, dict[int, Path]]]:
    """(label, {setup: runs folder}), test 11 first, then the test 12 variants in a fixed order."""
    out = [("test 9 options (1-20 cm)", {s: TEST11 / d / "runs" / "ladder-1-2-5-10-20" for s, d in SETUP_DIRS.items()}),
           ("test 11 (0.5, 1, 2 cm)", {s: TEST11 / d / "runs" / "ladder-0.5-1-2" for s, d in SETUP_DIRS.items()})]
    order = ["none", "step", "axes", "both", "distance", "two_options"]
    found = {p.name.removeprefix("wording-") for d in SETUP_DIRS.values() for p in (HERE / d / "runs").glob("wording-*")}
    for v in sorted(found, key=lambda v: order.index(v) if v in order else len(order)):
        out.append((f"test 12 {v}", {s: HERE / d / "runs" / f"wording-{v}" for s, d in SETUP_DIRS.items()}))
    return out


def load_runs(folder: Path) -> dict:
    """{(scene, policy): run JSON}, the latest run of each."""
    runs = {}
    for p in sorted(folder.glob("*/*.json")):
        if p.name.endswith("_replay.json"):
            continue
        _, scene, policy = p.parent.name.split("_", 2)
        runs[(scene, policy)] = json.loads(p.read_text()) | {"_path": str(p)}
    return runs


def scores(run: dict) -> list[dict]:
    return [e["router"]["movement_score"] for e in run["states"] if e.get("router", {}).get("movement_score")]


def got_cm(item: dict) -> float:
    return float(item["got"].split()[0])


def counts(run: dict) -> dict:
    sc = scores(run)
    items = [i for s in sc for i in s["steps"]]
    axes = [s["axes"] for s in sc if s["axes"] is not None]
    return {"axes": (sum(axes), len(axes)), "steps": (sum(i["ok"] for i in items), len(items)),
            "short": sum(got_cm(i) < i["expected"] for i in items), "over": sum(got_cm(i) > i["remaining"] for i in items)}


def outcome(s: dict) -> str:
    return "finished" if s.get("task_finished") else str(s.get("stop_reason"))


def distance(s: dict, setup: int) -> str:
    return str(s["final_cube_to_target_cm"]) if setup == 1 else f"{s['final_cube_1_to_target_cm']} / {s['final_cube_2_to_stack_cm']}"


def stack_check(run: dict) -> str:
    """Verdict of the replay of test 9 after the gripper has left, when the replay log exists."""
    log = Path(run["_path"][: -len(".json")] + "_replay.log")
    if not log.exists():
        return "-"
    m = re.search(r"after_settling:.*?cube 2 .*?, ([\d.]+) cm sideways of cube 1.*?stacked: (\w+)", log.read_text())
    return f"{'stands' if m.group(2) == 'True' else 'falls'}, {m.group(1)} cm" if m else "?"


def main() -> None:
    srcs = sources()
    data = {(label, setup): load_runs(folders[setup]) for label, folders in srcs for setup in SETUP_DIRS}
    for setup in SETUP_DIRS:
        scenes = sorted({sc for (label, st), runs in data.items() if st == setup for sc, _ in runs})
        print(f"\n### Setup {setup}, steps per scene\n")
        print("| Scene | Policy | " + " | ".join(label for label, _ in srcs) + " |")
        print("|---|---|" + "---|" * len(srcs))
        for policy in ("rules", "openjev"):
            for sc in scenes:
                cells = []
                for label, _ in srcs:
                    r = data[(label, setup)].get((sc, policy))
                    cells.append("-" if r is None else f"{r['summary']['steps']}" + ("" if outcome(r["summary"]) == "finished" else f" ({outcome(r['summary'])})"))
                print(f"| {sc} | {policy} | " + " | ".join(cells) + " |")

        dist = "Final cube to target, cm" if setup == 1 else "Final cube 1 to target / cube 2 to stack, cm"
        extra = "" if setup == 1 else " Stack after the gripper leaves, cube 2 sideways of cube 1 |"
        print(f"\n### Setup {setup}, test 12 runs\n")
        print(f"| Scene | Variant | Policy | Outcome | Steps | {dist} | Next action right | Moves entirely right | Axes right | Step answers right | Short | Overshoots |{extra}")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|" + ("" if setup == 1 else "---|"))
        for label, _ in srcs:
            if not label.startswith("test 12"):
                continue
            runs = data[(label, setup)]
            for key in sorted(runs, key=lambda k: (k[1] != "rules", k[0])):
                r, s = runs[key], runs[key]["summary"]
                head = f"| {key[0]} | {label.removeprefix('test 12 ')} | {key[1]} | {outcome(s)} | {s['steps']} | {distance(s, setup)} |"
                if key[1] == "rules":
                    print(head + " - | - | - | - | - | - |" + ("" if setup == 1 else " - |"))
                    continue
                c, na, mv = counts(r), s["next_action_agrees_with_rules"], s["movement_agrees_with_rules"]
                print(head + f" {na['right']} / {na['n']} | {mv['right']} / {mv['n']} | {c['axes'][0]} / {c['axes'][1]} | "
                      f"{c['steps'][0]} / {c['steps'][1]} | {c['short']} | {c['over']} |" + ("" if setup == 1 else f" {stack_check(r)} |"))

    print("\n### Router totals\n")
    print("| Setup | Source | Runs | Finished | Steps, median | Next action right | Moves entirely right | Axes right | Step answers right | Short | Overshoots | Per step, ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for setup in SETUP_DIRS:
        for label, _ in srcs:
            rs = [r for (sc, pol), r in data[(label, setup)].items() if pol == "openjev"]
            if not rs:
                continue
            sums, cs = [r["summary"] for r in rs], [counts(r) for r in rs]
            tot = lambda k: [sum(s[k][f] for s in sums) for f in ("right", "n")]   # noqa: E731
            add = lambda k: [sum(c[k][i] for c in cs) for i in (0, 1)]              # noqa: E731
            na, mv, ax, st = tot("next_action_agrees_with_rules"), tot("movement_agrees_with_rules"), add("axes"), add("steps")
            print(f"| {setup} | {label} | {len(rs)} | {sum(bool(s.get('task_finished')) for s in sums)} | {statistics.median(s['steps'] for s in sums)} | "
                  f"{na[0]} / {na[1]} | {mv[0]} / {mv[1]} | {ax[0]} / {ax[1]} | {st[0]} / {st[1]} | {sum(c['short'] for c in cs)} | "
                  f"{sum(c['over'] for c in cs)} | {statistics.mean(s['step_ms_mean'] for s in sums):.0f} |")

    print("\n### Step answers of the router by remaining distance, both setups\n")
    print("| Source | Remaining, cm | Answers | Right | Answer counts |\n|---|---|---|---|---|")
    for label, _ in srcs:
        table = defaultdict(Counter)
        for setup in SETUP_DIRS:
            for (sc, pol), r in data[(label, setup)].items():
                if pol != "openjev":
                    continue
                for s in scores(r):
                    for i in s["steps"]:
                        band = next(b[0] for b in BANDS if b[1] <= i["remaining"] < b[2])
                        table[band][i["got"]] += 1
                        table[band]["right"] += bool(i["ok"])
        for band, _, _ in BANDS:
            c = table[band]
            n = sum(v for k, v in c.items() if k != "right")
            if n:
                answers = ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: float(kv[0].split()[0]) if kv[0] != "right" else 0) if k != "right")
                print(f"| {label} | {band} | {n} | {100 * c['right'] / n:.1f} % | {answers} |")


if __name__ == "__main__":
    main()
