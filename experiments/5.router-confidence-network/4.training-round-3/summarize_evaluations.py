"""One comparison table from the evaluation JSON files of several splits and targets (standard library).

    .venv/bin/python 4.training-round-3/summarize_evaluations.py --files 4.training-round-3/evaluation/*.json --out 4.training-round-3/evaluation/summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(v, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "-" if v != v else f"{v:.{digits}f}"
    return str(v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = ["# Evaluation summary", ""]
    for path in sorted(args.files):
        r = json.loads(path.read_text())
        lines += [f"## {r['split']} split, target {r['target']}", "",
                  f"{r['n_rows']} eligible rows ({r['n_pos']} positive) from {r['n_rollouts']} rollouts and {r['n_episodes']} episodes; "
                  f"{r['n_events']} failure events; {r['n_recovery_rows']} rows inside successful recoveries. Source: `{path.name}`.", "",
                  "| Method | Threshold | Precision | Recall | F1 | AP | AUROC | Flagged | Events detected | Delay (rows) | False interventions in recoveries | ECE | Brier | Yaw MAE deg |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, m in r["methods"].items():
            a, ev, fi, cal = m["at_threshold"], m["event_detection"], m["false_interventions_in_recoveries"], m["calibration"]
            det = f"{ev['detected']}/{ev['events']}" if "detected" in ev else fmt(ev.get("rate"), 2)
            lines.append(f"| {name} | {fmt(m.get('threshold'), 2)} | {fmt(a.get('precision'))} | {fmt(a.get('recall'))} | {fmt(a.get('f1'))} | {fmt(a.get('ap'))} | "
                         f"{fmt(a.get('auroc'))} | {fmt(a.get('escalation'))} | {det} | {fmt(ev.get('delay_mean_rows'), 1)} | {fmt(fi.get('flagged'), 1)}/{fi.get('n_rows', r['n_recovery_rows'])} | "
                         f"{fmt(cal.get('ece'))} | {fmt(cal.get('brier'))} | {fmt(m.get('yaw', {}).get('mae_deg'), 2)} |")
        lines.append("")
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
