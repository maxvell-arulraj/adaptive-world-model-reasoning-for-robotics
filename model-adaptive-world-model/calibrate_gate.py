#!/usr/bin/env python3
"""Validation threshold of the confidence gate, reproduced from the round 9 evaluation rule.

For every run of a round 9 configuration (default ``F-gru-h16-dec64-lr3e4-sum``, five seeds), the validation rows of
``dataset_v9_grasp.npz`` are scored through ``adaptive_wm.gate.ConfidenceGate.score_many`` (the scoring path used on
line) at the checkpoint of the chosen rule (default ``smooth10``, the rule of ``eval_v9.py``). The threshold is the score
of the validation positive row at 90 % validation recall (``eval_v9.threshold_at_recall``). The script checks that the
rows are the ones the run was trained against (``val_rows.npz``) and compares the threshold and the validation AP with
``10.training-round-9/eval/eval_runs.csv``; the result goes to ``config/gate_calibration.json``.

Only the validation split is read (the test split and the held-out sets stay closed). Runs in the experiment 5 venv
(it has scikit-learn for the AP of ``train_r3.flag_metrics``):

    ../experiments/5.router-confidence-network/.venv/bin/python calibrate_gate.py
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adaptive_wm import gate as G  # noqa: E402
from adaptive_wm import paths  # noqa: E402

import train_r3 as t3  # noqa: E402  (on sys.path through adaptive_wm.paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-name", default="F-gru-h16-dec64-lr3e4-sum")
    parser.add_argument("--rule", default="smooth10", choices=["smooth10", "best_ap", "best_loss", "last"])
    parser.add_argument("--target-recall", type=float, default=0.9)
    parser.add_argument("--dataset", type=Path, default=paths.R9 / "dataset_v9_grasp.npz")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    data = t3.load_dataset_v3(args.dataset)
    y_full, usable = t3.target_arrays(data, "outcome")
    rows = np.where(usable & (data["split"] == "val"))[0]
    items = t3.history_items(data)
    ref = {(r["config"], int(r["seed"])): r for r in csv.DictReader((paths.R9 / "eval" / "eval_runs.csv").open()) if r["set"] == "val"}
    out_file = paths.CONFIG_DIR / "gate_calibration.json"
    out = json.loads(out_file.read_text()) if out_file.exists() else {"runs": {}}
    runs = sorted(p.parent for p in (paths.R9 / "train_runs").glob(f"*_{args.config_name}_seed*/summary.json"))
    if not runs:
        sys.exit(f"no run of {args.config_name}")
    print(f"dataset {args.dataset.name} sha256 {data['sha256'][:16]}; validation rows {len(rows)} (positives {int(y_full[rows].sum())})")
    for run in runs:
        gate = G.ConfidenceGate(run, args.rule, threshold=0.5, device=args.device)
        vr = np.load(run / "val_rows.npz")
        assert np.array_equal(vr["row"], rows), f"{run.name}: validation rows differ from the training ones"
        X = data["X"]
        if gate.summaries:
            X = np.concatenate([X, t3.hist_summary_features(data)], axis=1)
        if gate.recurrent:
            win, lengths = t3.windows(data, items, rows, gate.history_len)
            p, _ = gate.score_many(X[rows], win, lengths)
        else:
            p, _ = gate.score_many(X[rows])
        p = p.astype(np.float64)
        y = y_full[rows]
        thr = G.threshold_at_recall(y, p, args.target_recall)
        m = t3.flag_metrics(y, p, thr)
        ap = float(t3.flag_metrics(y, p)["ap"])
        r = ref.get((args.config_name, gate.config["seed"])) if args.rule == "smooth10" else None
        entry = {"config": args.config_name, "seed": gate.config["seed"], "rule": args.rule, "epoch": gate.epoch,
                 "checkpoint": os.path.relpath(Path(gate.checkpoint).resolve(), paths.ROOT),   # repository-relative
                 "threshold": thr, "target_recall": args.target_recall, "val_ap": ap, "val_rows": int(len(rows)), "val_positives": int(y.sum()),
                 "val_recall_at_threshold": m["recall"], "val_precision_at_threshold": m["precision"], "val_flagged_at_threshold": m["escalation"],
                 "device": args.device, "dataset_sha256": data["sha256"],
                 "eval_v9": None if r is None else {"threshold": float(r["threshold"]), "ap": float(r["ap"]), "epoch": int(r["epoch"]),
                                                    "threshold_abs_diff": abs(float(r["threshold"]) - thr), "ap_abs_diff": abs(float(r["ap"]) - ap)},
                 "written": datetime.datetime.now().isoformat(timespec="seconds")}
        out["runs"].setdefault(run.name, {})[args.rule] = entry
        ev = entry["eval_v9"]
        print(f"{run.name}: epoch {gate.epoch} threshold {thr:.6f} val AP {ap:.4f} recall {m['recall']:.3f} precision {m['precision']:.3f} "
              f"flagged {m['escalation']:.3f}" + ("" if ev is None else f" | eval_v9 threshold {ev['threshold']:.6f} AP {ev['ap']:.4f} "
                                                                     f"(diff {ev['threshold_abs_diff']:.2e} / {ev['ap_abs_diff']:.2e})"))
    out["note"] = ("thresholds of round 9 gate runs, reproduced by calibrate_gate.py from the validation split of dataset_v9_grasp.npz "
                   "(test and held-out sets not read)")
    paths.CONFIG_DIR.mkdir(exist_ok=True)
    out_file.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
