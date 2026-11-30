#!/usr/bin/env python3
"""Report of trial 3 (training scenes) against pass rules fixed before the trial; reads the per-run labels only.

Trial 3 tests the two triggers found in the grasp attempts of the training and validation runs (README, "Step 1"):

* ``slip_grasp`` for "grip slipped" failures (labels v5.0 ``immediate_error:hold_lost_slip``);
* ``twist_nudge_at_close`` again, to confirm its slips (in trial 2, 4 of its 5 came from one stuck run);
* ``high_router_close_first`` / ``_stack`` for stuck runs (two cubes, a never-fixed chain of 3 or more tries), which
  go to the stuck held-out set.

Pass rules (fixed on 2026-11-13 before the trial):

1. ``slip_grasp``: grip-slipped windows per run at least 0.33 (three times 0.11, the best setup so far,
   ``edge_twist_grasp``), on at least 5 different scenes;
2. ``slip_grasp``: problem windows per run at least 0.38 (twice the round 7 baseline 0.19) and an unclear share of at
   most 40 %;
3. ``high_router_close_*``: at least 3 stuck runs out of 20, on at least 2 different scenes.

Output: ``trial/report_trial3.md``.

    .venv/bin/python 9.training-round-8/trial3_report.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIP_BEST, BASELINE = 0.11, 0.19
SETUPS = ("slip_grasp", "twist_nudge_at_close", "high_router_close_first", "high_router_close_stack")


def slips(r: dict) -> int:
    return sum(int(kv.split(":")[1]) for kv in r["error_types"].split(";") if kv.startswith("hold_lost_slip"))


def stuck(r: dict) -> bool:
    return r["scene_kind"] != "single" and int(r["unrecovered_chains"] or 0) > 0 and int(r["longest_chain"] or 0) >= 3


def main() -> None:
    rows = [r for r in csv.DictReader((HERE / "labels" / "run_labels_development.csv").open())
            if r["manifest"] == "r8_trial3" and r["run_label"] != "invalid_setup"]
    L = ["# Trial 3 report (training scenes)", "",
         "Per-run labels (round 6 detectors, labels v5.0, unchanged). Pass rules fixed before the trial (see `trial3_report.py`).", "",
         "| Setup | Valid runs | No failed grasp | Recovered | True failure | Problem windows per run | Grip-slipped windows per run | Scenes with a slip | Slow windows per run | Unclear share | Stuck runs |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    stat = {}
    for s in SETUPS:
        g = [r for r in rows if r["setup"] == s]
        if not g:
            continue
        c = Counter(r["run_label"] for r in g)
        prob = sum(int(r["windows_problem_fast"]) + int(r["windows_problem_slow"]) for r in g)
        acc = sum(int(r["windows_acceptable"]) for r in g)
        unc = sum(int(r["windows_unclear"]) for r in g)
        sl = sum(slips(r) for r in g)
        st = [r for r in g if stuck(r)]
        stat[s] = dict(n=len(g), prob=prob / len(g), slip=sl / len(g), slip_scenes=len({r["scene"] for r in g if slips(r)}),
                       unclear=unc / max(prob + acc + unc, 1), stuck=len(st), stuck_scenes={r["scene"] for r in st})
        L.append(f"| {s} | {len(g)} | {c['no_failed_grasp']} | {c['recovered']} | {c['true_failure_fast'] + c['true_failure_slow']} | "
                 f"{prob / len(g):.2f} | {sl / len(g):.2f} | {stat[s]['slip_scenes']} | {sum(int(r['windows_problem_slow']) for r in g) / len(g):.2f} | "
                 f"{stat[s]['unclear']:.0%} | {len(st)} |")
    sg = stat.get("slip_grasp", dict(n=0, prob=0, slip=0, slip_scenes=0, unclear=1))
    hi = [stat[s] for s in ("high_router_close_first", "high_router_close_stack") if s in stat]
    n_stuck, stuck_scenes = sum(h["stuck"] for h in hi), set().union(*[h["stuck_scenes"] for h in hi]) if hi else set()
    rules = {"1_slip_3x_on_5_scenes": sg["slip"] >= 3 * SLIP_BEST - 1e-9 and sg["slip_scenes"] >= 5,
             "2_problem_2x_unclear_40pct": sg["prob"] >= 2 * BASELINE - 1e-9 and sg["unclear"] <= 0.40,
             "3_stuck_3_runs_2_scenes": n_stuck >= 3 and len(stuck_scenes) >= 2}
    L += ["", f"Grip-slipped windows per run of `slip_grasp`: x{sg['slip'] / SLIP_BEST:.2f} the best setup so far ({SLIP_BEST}); "
              f"problem windows per run x{sg['prob'] / BASELINE:.2f} the round 7 baseline ({BASELINE}); "
              f"stuck runs of the too-high close: {n_stuck} on {len(stuck_scenes)} scenes.", "",
          "Pass rules: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in rules.items())]
    (HERE / "trial").mkdir(exist_ok=True)
    (HERE / "trial" / "report_trial3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
