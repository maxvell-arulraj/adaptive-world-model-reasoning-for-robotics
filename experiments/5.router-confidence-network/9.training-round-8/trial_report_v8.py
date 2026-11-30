#!/usr/bin/env python3
"""Does repeating the disturbance give more failures, and more slow failures, than round 7? The trial report of round 8.

Compares the router runs of a round 8 manifest (training scenes) with the round 7 baseline: the round 7 main-run
variants of ``edge_twist_grasp`` and ``nudge_at_close`` on training scenes (the two setups the round 8 families
repeat). Everything is read with the round 6 detectors and labels v5.0, unchanged. Per family: valid runs, repeats
fired, grasp attempts, failed grasps, retry chains by length, and the roles of the grasp-retry windows (problematic
fast and slow, acceptable, ambiguous), per valid run.

The pass rules were fixed before the trial ran (README, "Trial"):

1. problematic grasp-retry windows per valid run at least **2 x** the baseline (about double the failures);
2. slow-failure windows (``prolonged_no_progress`` or ``no_progress_to_terminal``) per valid run at least **3 x** the
   baseline, and at least **5** of them in the trial (the baseline holds only 3 in 171 runs, so the ratio alone would
   pass on two windows);
3. ambiguous windows (left out of the rows) at most **40 %** of the grasp-retry windows that are not masked.

Output: ``trial/report_<manifest>.md`` and ``.json``.

    .venv/bin/python 9.training-round-8/trial_report_v8.py --manifest trial
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import audit_mechanisms as am  # noqa: E402
import check_repeats as cr  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v7 as sv  # noqa: E402

BASELINE = ("edge_twist_grasp", "nudge_at_close")
R7_RUNS = HERE.parent / "8.training-round-7" / "runs" / "main" / "train"
SLOW = ("prolonged_no_progress",)


def stats(srcs: list, split_map: dict, family_of) -> dict:
    rows, inst = am.collect(srcs, mv.Params(), mv.l5.Params(), split_map)
    out = defaultdict(lambda: defaultdict(float))
    for src in srcs:
        run = json.loads(src.path.read_text())
        f = family_of(run)
        s = out[f]
        s["runs"] += 1
        if not run["summary"]["setup_valid"]:
            continue
        s["valid"] += 1
        if "repeats" in run["spec"]["params"]:
            planned, n = cr.fired(run)
            s["repeats_planned"] += planned
            s["repeats_fired"] += n
        tr = mv.l5.trace_of(run, mv.l5.Params())
        att = mv.attempts_of(run, tr)
        failed = [a for a in att if not a.success and a.failure]
        s["attempts"] += len(att)
        s["failed_grasps"] += len(failed)
        s["runs_2plus_failed"] += int(len(failed) >= 2)
        s["task_finished"] += int(bool(run["summary"]["stable_success"]))
    fam_of_id = {}
    for src in srcs:
        run = json.loads(src.path.read_text())
        fam_of_id[f"{src.manifest}/{run['id']}"] = family_of(run)
    for i in inst:
        if i["mechanism"] != "grasp_retry":
            continue
        s = out[fam_of_id[i["id"]]]
        n = i["attempts"]
        s["chains"] += 1
        s["chains_recovered"] += int(i["recovered"])
        s["chains_" + ("2" if n == 2 else "3" if n == 3 else "4-5" if n <= 5 else "6+")] += 1
    for r in rows:
        if r["mechanism_tag"] != "grasp_retry":
            continue
        s = out[fam_of_id[r["id"]]]
        role = r["role"]
        if role == "problematic":
            slow = r["reason_class"] == "prolonged_no_progress"
            s["problematic"] += 1
            s["problematic_slow" if slow else "problematic_fast"] += 1
        else:
            s[role] += 1
    for f, s in out.items():
        v = max(1.0, s["valid"])
        for k in ("problematic", "problematic_slow", "problematic_fast", "acceptable", "ambiguous", "failed_grasps", "attempts"):
            s[k + "_per_run"] = s[k] / v
        usable = s["problematic"] + s["acceptable"] + s["ambiguous"]
        s["ambiguous_share"] = s["ambiguous"] / usable if usable else 0.0
        s["problem_share"] = s["problematic"] / (s["problematic"] + s["acceptable"]) if s["problematic"] + s["acceptable"] else 0.0
    return {f: dict(s) for f, s in out.items()}


def total(st: dict, fams) -> dict:
    t = defaultdict(float)
    for f in fams:
        for k, v in st.get(f, {}).items():
            if not k.endswith(("_per_run", "_share")):
                t[k] += v
    v = max(1.0, t["valid"])
    for k in ("problematic", "problematic_slow", "problematic_fast", "acceptable", "ambiguous", "failed_grasps", "attempts"):
        t[k + "_per_run"] = t[k] / v
    usable = t["problematic"] + t["acceptable"] + t["ambiguous"]
    t["ambiguous_share"] = t["ambiguous"] / usable if usable else 0.0
    t["problem_share"] = t["problematic"] / (t["problematic"] + t["acceptable"]) if t["problematic"] + t["acceptable"] else 0.0
    return dict(t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="trial")
    args = parser.parse_args()
    split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
    r8 = [sv.Source(p, f"r8_{args.manifest}", 8) for p in sorted((HERE / "runs" / args.manifest / "train").glob("*/*.json"))]
    base = [sv.Source(p, "main", 7) for p in sorted(R7_RUNS.glob("*/*.json"))]
    base = [s for s in base if json.loads(s.path.read_text())["spec"]["family"] in BASELINE]
    st8 = stats(r8, split_map, lambda run: run["spec"]["family"])
    st7 = stats(base, split_map, lambda run: "round7:" + run["spec"]["family"])
    t8, t7 = total(st8, st8), total(st7, st7)
    ratio = {k: (t8[k] / t7[k] if t7.get(k) else float("inf")) for k in ("problematic_per_run", "problematic_slow_per_run")}
    rules = {"1_problematic_2x": ratio["problematic_per_run"] >= 2.0, "2_slow_3x_and_5": ratio["problematic_slow_per_run"] >= 3.0 and t8["problematic_slow"] >= 5,
             "3_ambiguous_at_most_40pct": t8["ambiguous_share"] <= 0.40}
    cols = [("valid", "Valid runs", "{:.0f}"), ("repeats_fired", "Repeats fired", "{:.0f}"), ("attempts_per_run", "Tries per run", "{:.2f}"),
            ("failed_grasps_per_run", "Failed grasps per run", "{:.2f}"), ("runs_2plus_failed", "Runs with 2+ failed", "{:.0f}"),
            ("chains", "Retry chains", "{:.0f}"), ("chains_6+", "Chains of 6+ tries", "{:.0f}"),
            ("problematic_per_run", "Problem windows per run", "{:.2f}"), ("problematic_slow_per_run", "Slow-failure windows per run", "{:.2f}"),
            ("acceptable_per_run", "Recovery windows per run", "{:.2f}"), ("ambiguous_share", "Unclear share", "{:.0%}"),
            ("problem_share", "Problem share of the rows", "{:.0%}"), ("task_finished", "Task finished", "{:.0f}")]
    L = [f"# Round 8 trial report `{args.manifest}`", "",
         f"Round 8 runs on training scenes against the round 7 baseline (main run, training scenes, {', '.join(BASELINE)}). "
         "Round 6 detectors and labels v5.0, unchanged.", "",
         "| Family | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, s in sorted(st8.items()) + [("**round 8, all**", t8)] + sorted(st7.items()) + [("**round 7 baseline, all**", t7)]:
        L.append(f"| {name} | " + " | ".join(c[2].format(s.get(c[0], 0)) for c in cols) + " |")
    L += ["", f"Ratios to the baseline: problem windows per run x{ratio['problematic_per_run']:.2f}, slow-failure windows per run "
          f"x{ratio['problematic_slow_per_run']:.2f}; unclear share {t8['ambiguous_share']:.0%}.", "",
          "Pass rules (fixed before the trial): " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in rules.items())]
    (HERE / "trial").mkdir(exist_ok=True)
    (HERE / "trial" / f"report_{args.manifest}.md").write_text("\n".join(L) + "\n")
    (HERE / "trial" / f"report_{args.manifest}.json").write_text(json.dumps({"round8": st8, "round7_baseline": st7, "total8": t8, "total7": t7,
                                                                             "ratios": ratio, "rules": rules}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
