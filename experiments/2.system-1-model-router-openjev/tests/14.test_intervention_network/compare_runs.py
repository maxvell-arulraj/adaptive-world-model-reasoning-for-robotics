"""Tabulate the runs of test 14: one markdown table per setup from the summary.json of every run (standard library).

    python3 compare_runs.py                 (from the test 14 folder)
    python3 compare_runs.py --setup 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUPS = {1: HERE / "1.classic_episode_setup" / "runs", 2: HERE / "2.extended_episode_setup" / "runs"}


def rows_of(setup: int) -> list[str]:
    out = []
    for p in sorted(SETUPS[setup].glob("*/summary.json")):
        s = json.loads(p.read_text())
        outcome = "finished" if s["stop_reason"] == "finished" else s["stop_reason"]
        t = s["task"]
        dist = f"{100 * t['cube_to_target_m']:.2f}" if setup == 1 else f"{100 * t['cube_1_to_target_m']:.2f} / {100 * t['cube_2_side_m']:.2f}" + ("" if t["supported"] else " (not stacked)")
        rc, oc = s["rule_confusion"], s["outcome_confusion_post_hoc"]
        out.append(f"| {s['run'].split('_')[0]} | {s['scene']} | {Path(s['network_run']).name} ({s['model']}) | {s['mode']} | {s['threshold']:.2f} | {outcome} | {s['steps']} | "
                   f"{'yes' if s['stable_success'] else 'no'} | {s['grasp_attempts']} | {dist} | {s['interventions']} / {s['judged']} | "
                   f"tp {rc['tp']} fp {rc['fp']} fn {rc['fn']} tn {rc['tn']} | tp {oc['tp']} fp {oc['fp']} fn {oc['fn']} tn {oc['tn']} (masked {oc['masked']}) | {s['network_ms_mean']} |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=int, choices=[1, 2], default=None)
    args = parser.parse_args()
    for setup in ([args.setup] if args.setup else [1, 2]):
        title = "Setup 1: one cube" if setup == 1 else "Setup 2: two cubes"
        dist = "Final cube to target, cm" if setup == 1 else "Cube 1 to target / cube 2 sideways of cube 1, cm"
        print(f"\n### {title}\n")
        print(f"| Run | Scene | Network | Mode | Threshold | Outcome | Steps | Stable | Grasp attempts | {dist} | Interventions / judged | "
              f"Against the rule flag | Against the post-hoc outcome label | Network ms |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        print("\n".join(rows_of(setup)))


if __name__ == "__main__":
    main()
