#!/usr/bin/env python3
"""Compare one log of test 7 with SemIf and one log of test 7 with OpenJev, case by case.

Reads the log lines both scripts write (cases, ANSWERS, latency summary), recomputes the ground truth of every answer from
the offsets of the case, and prints: whether the two logs ran the same cases, success rate per question, how often the two
models give the same answer, and the latency of each side. Only the standard library is used, so no model is loaded.

    python3 tests/7.test_pick_place_path/compare_with_openjev.py <semif log> \\
        [--openjev ../2.system-1-model-router-openjev/tests/7.test_pick_place_path/test_pick_place_path_20261025-205006.log]
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

AXES = ("X", "Y", "Z")
STEP_SIZES = [5, 10, 20]
DEFAULT_OPENJEV = (Path(__file__).resolve().parents[3] / "2.system-1-model-router-openjev" / "tests" / "7.test_pick_place_path"
                   / "test_pick_place_path_20261025-205006.log")
CASE = re.compile(r"^\[case (\d+)/\d+\] phase=(\w+) expected='([^']+)' move offsets=\(([^)]*)\) margins top=\S+ pair=(\S+)")
LATENCY = re.compile(r"^\s{4}(\S.*?)\s+n=\s*(\d+) mean=\s*(\d+) ms median=\s*(\d+) ms")
LOAD = re.compile(r"engine loaded in ([\d.]+) s; warm-up (\d+) ms")
QUESTIONS = ["q1", "axes"] + [f"{kind}_{ax}" for ax in AXES for kind in ("sign", "step")]


def parse(path: Path) -> dict:
    log = {"cases": [], "latency": {}, "load": None}
    in_latency = False
    for line in path.read_text().splitlines():
        if match := CASE.match(line):
            log["cases"].append({"phase": match[2], "expected": match[3], "d": tuple(int(v) for v in match[4].split(",")),
                                 "pair": match[5], "answers": {}})
        elif line.startswith("  ANSWERS "):
            log["cases"][-1]["answers"] = ast.literal_eval(line[len("  ANSWERS "):])
        elif match := LOAD.search(line):
            log["load"] = (float(match[1]), int(match[2]))
        elif line.startswith("  latency per sub-question"):
            in_latency = True
        elif in_latency:
            if match := LATENCY.match(line):
                log["latency"][match[1]] = (int(match[2]), int(match[3]), int(match[4]))
            else:
                in_latency = False
    return log


def best_pairs(d) -> set:
    sums = {AXES[i] + AXES[j]: abs(d[i]) + abs(d[j]) for i in range(3) for j in range(i + 1, 3)}
    return {pair for pair, total in sums.items() if total == max(sums.values())}


def is_right(case: dict, question: str, selected: str) -> bool:
    d = case["d"]
    if question == "q1":
        return selected == case["expected"]
    if question == "axes":
        return selected in best_pairs(d)
    value = d[AXES.index(question[-1])]
    if question.startswith("sign"):
        return selected == f"{'+' if value > 0 else '-'}{question[-1]}"
    fits = [v for v in STEP_SIZES if v <= abs(value)]
    return selected == f"{max(fits) if fits else min(STEP_SIZES)} cm"


def rates(log: dict) -> dict:
    """question -> (right, asked), with ``move`` for the kept moves right on axes, and on sign and step of the chosen axes."""
    out = {name: [0, 0] for name in QUESTIONS + ["move"]}
    for case in log["cases"]:
        answers = case["answers"]
        for name, (selected, _) in answers.items():
            out[name][0] += is_right(case, name, selected)
            out[name][1] += 1
        if "axes" in answers:
            chosen = answers["axes"][0]
            keys = [f"{kind}_{ax}" for ax in chosen if ax in AXES for kind in ("sign", "step")]
            if all(key in answers for key in keys):
                out["move"][1] += 1
                out["move"][0] += is_right(case, "axes", chosen) and all(is_right(case, key, answers[key][0]) for key in keys)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("semif", type=Path, help="log of this test")
    parser.add_argument("--openjev", type=Path, default=DEFAULT_OPENJEV, help="log of the OpenJev test (default: its fastest run)")
    args = parser.parse_args()
    semif, openjev = parse(args.semif), parse(args.openjev)
    print(f"SemIf   : {args.semif.name}\nOpenJev : {args.openjev.name}\n")

    same = [(a["phase"], a["d"]) for a in semif["cases"]] == [(b["phase"], b["d"]) for b in openjev["cases"]]
    print(f"same cases in the same order: {same} ({len(semif['cases'])} and {len(openjev['cases'])} cases)\n")

    print(f"{'success rate':<14}{'SemIf':>18}{'OpenJev':>18}")
    semif_rates, openjev_rates = rates(semif), rates(openjev)
    for name in QUESTIONS + ["move"]:
        cells = [f"{100 * r / n:.1f}% ({r}/{n})" if n else "-" for r, n in (semif_rates[name], openjev_rates[name])]
        print(f"{name:<14}{cells[0]:>18}{cells[1]:>18}")
    print()

    if same:
        agree, total, gap, differences = 0, 0, 0.0, []
        for i, (a, b) in enumerate(zip(semif["cases"], openjev["cases"]), 1):
            for name in set(a["answers"]) & set(b["answers"]):
                total += 1
                if a["answers"][name][0] == b["answers"][name][0]:
                    agree += 1
                    gap = max(gap, abs(a["answers"][name][1] - b["answers"][name][1]))
                else:
                    differences.append(f"  case {i} {name} {a['d']}: SemIf {a['answers'][name]}, OpenJev {b['answers'][name]}")
        print(f"same answer: {agree}/{total} ({100 * agree / max(1, total):.1f}%); largest probability gap on agreeing answers: {gap:.3f}")
        print("\n".join(differences) + ("\n" if differences else ""))

    print(f"{'latency (mean / median, ms)':<32}{'SemIf':>14}{'OpenJev':>14}{'ratio of means':>16}")
    for name in dict.fromkeys(list(openjev["latency"]) + list(semif["latency"])):
        a, b = semif["latency"].get(name), openjev["latency"].get(name)
        cells = [f"{v[1]} / {v[2]}" if v else "-" for v in (a, b)]
        ratio = f"{b[1] / a[1]:.2f}x faster" if a and b and a[1] else ""
        print(f"{name:<32}{cells[0]:>14}{cells[1]:>14}{ratio:>16}")
    if semif["load"] and openjev["load"]:
        print(f"{'engine load (s) / warm-up (ms)':<32}{semif['load'][0]:>8.1f} / {semif['load'][1]:<3}{openjev['load'][0]:>8.1f} / {openjev['load'][1]}")


if __name__ == "__main__":
    main()
