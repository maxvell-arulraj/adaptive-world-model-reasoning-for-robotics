#!/usr/bin/env python3
"""Collect the round 9 ablation runs (``train_runs/*/summary.json``) into tables:

* ``ablation/results_runs.csv``: one line per run and selection rule (``best_ap``, ``best_loss``, ``last``,
  ``smooth10``) with the settings of the run and the validation metrics at the chosen epoch;
* ``ablation/results_configs.csv``: one line per configuration and rule, mean and standard deviation over the seeds;
* ``ablation/results.md``: per stage, the configurations sorted by mean validation AP under ``smooth10`` (the main
  rule), with the macro AP over the three failure types, the AP and recall per type, AUROC, plain BCE, ECE, the epoch
  chosen and the size of the network.

Validation only (the test split is not in the dataset).

    .venv/bin/python 10.training-round-9/results_v9.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RULES = ("smooth10", "best_ap", "best_loss", "last")
SETTINGS = ("stage", "name", "seed", "model", "summaries", "history_len", "gru_hidden", "gru_layers", "pooling", "hidden", "dropout", "lr", "weight_decay",
            "batch_size", "rollout_cap", "type_weights", "epochs", "n_params")
METRICS = ("val_ap", "val_ap_macro", "val_ap_cube_pushed", "val_ap_grip_slipped", "val_ap_slow", "val_recall_cube_pushed", "val_recall_grip_slipped",
           "val_recall_slow", "val_auroc", "val_bce_plain", "val_ece", "val_brier", "train_ap", "epoch")


def setting(cfg: dict, k: str):
    v = cfg.get(k)
    return " ".join(str(x) for x in v) if isinstance(v, list) else v


def collect() -> list[dict]:
    out = []
    for p in sorted((HERE / "train_runs").glob("*/summary.json")):
        s = json.loads(p.read_text())
        cfg = s["config"]
        for rule in RULES:
            sel = s["selection"][rule]
            row = {"run": p.parent.name, "rule": rule, **{k: setting(cfg, k) for k in SETTINGS}, "seconds": round(s["seconds"], 1)}
            row.update({k: sel.get(k) for k in METRICS})
            out.append(row)
    return out


def aggregate(rows: list[dict]) -> list[dict]:
    g = defaultdict(list)
    for r in rows:
        g[(r["name"], r["rule"])].append(r)
    out = []
    for (name, rule), rs in g.items():
        a = {k: rs[0][k] for k in SETTINGS if k != "seed"}
        a.update({"rule": rule, "seeds": len(rs)})
        for k in METRICS:
            v = np.asarray([r[k] for r in rs if r[k] is not None], dtype=float)
            a[f"{k}_mean"], a[f"{k}_std"] = (float(np.nanmean(v)), float(np.nanstd(v))) if len(v) else (float("nan"), float("nan"))
        out.append(a)
    return out


def main() -> None:
    rows = collect()
    if not rows:
        print("no finished run")
        return
    agg = aggregate(rows)
    (HERE / "ablation").mkdir(exist_ok=True)
    for name, data in (("results_runs.csv", rows), ("results_configs.csv", agg)):
        with (HERE / "ablation" / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    L = ["# Round 9 ablation, validation results", "",
         "Mean ± standard deviation over the seeds; checkpoint rule `smooth10` (best mean validation AP over the 10 epochs ending at a "
         "saved checkpoint) unless stated. AP per type: the rows of that failure type against every negative row. Recall at the "
         "score 0.5.", ""]
    stages = sorted({a["stage"] for a in agg}, key=str)
    for st in stages:
        rs = sorted((a for a in agg if a["stage"] == st and a["rule"] == "smooth10"), key=lambda a: -a["val_ap_mean"])
        L += [f"## Stage {st}", "",
              "| Configuration | Seeds | Params | AP | AP macro | AP pushed | AP slipped | AP slow | Recall pushed / slipped / slow | AUROC | Plain BCE | ECE | Epoch | AP best_ap | AP best_loss | AP last |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in rs:
            other = {r: next(b for b in agg if b["name"] == a["name"] and b["rule"] == r) for r in ("best_ap", "best_loss", "last")}
            f = lambda k: f"{a[k + '_mean']:.3f} ± {a[k + '_std']:.3f}"  # noqa: E731
            L.append(f"| {a['name']} | {a['seeds']} | {a['n_params']} | {f('val_ap')} | {f('val_ap_macro')} | {a['val_ap_cube_pushed_mean']:.3f} | "
                     f"{a['val_ap_grip_slipped_mean']:.3f} | {a['val_ap_slow_mean']:.3f} | {a['val_recall_cube_pushed_mean']:.2f} / "
                     f"{a['val_recall_grip_slipped_mean']:.2f} / {a['val_recall_slow_mean']:.2f} | {a['val_auroc_mean']:.3f} | "
                     f"{a['val_bce_plain_mean']:.3f} | {a['val_ece_mean']:.3f} | {a['epoch_mean']:.0f} | "
                     + " | ".join(f"{other[r]['val_ap_mean']:.3f}" for r in ("best_ap", "best_loss", "last")) + " |")
        L.append("")
    (HERE / "ablation" / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
