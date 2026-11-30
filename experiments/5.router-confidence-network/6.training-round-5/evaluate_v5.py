#!/usr/bin/env python3
"""Evaluate trained runs on one split of a round 5 dataset, per category and per reason, on identical windows.

For every run folder (written by ``train_r3.py``) the usable windows of the split are scored with the run's best
checkpoint and judged at the run's own validation-chosen threshold. Reported per run, and as the mean over the runs
that share a name (the seeds):

* average precision, AUROC, precision, recall and flagged share over all usable windows, over the **tracked**
  categories only (grasping, lifting, carrying, placement, releasing), and with the slow recoveries left out;
* recall per reason class (prolonged no-progress, immediate error) and per immediate-error type;
* per category: positives, recall, and the false-alarm share on the negative windows;
* problem-containing trajectories detected (at least one positive window flagged) and the share of problem-free
  trajectories with at least one flagged window.

Scoring uses ``evaluate.score_run`` of round 3, unchanged. The split is read as stored: evaluating ``test`` or ``final``
is a deliberate act and is refused without ``--held-out``.

    .venv/bin/python 6.training-round-5/evaluate_v5.py --dataset 6.training-round-5/dataset_v5.npz --split val --runs 6.training-round-5/train_runs/*_v5_seed*
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
import evaluate as ev3  # noqa: E402  (round 3: score_run; imports train_r3 for the loaders)
import labels_v5 as l5  # noqa: E402

TRACKED = ["grasping", "lifting", "carrying", "placement", "releasing"]
flag_metrics = ev3.flag_metrics if hasattr(ev3, "flag_metrics") else None


def metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = p >= t
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    both = 0 < y.sum() < len(y)
    return {"n": int(len(y)), "positives": int(y.sum()), "ap": float(average_precision_score(y, p)) if both else float("nan"),
            "auroc": float(roc_auc_score(y, p)) if both else float("nan"), "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"), "flagged": float(pred.mean()) if len(y) else float("nan")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--held-out", action="store_true", help="allow the test and final splits")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.split in ("test", "final") and not args.held_out:
        parser.error("the test and final splits are evaluated only with --held-out")
    data = ev3.load_dataset_v3(args.dataset)
    extra = np.load(args.dataset, allow_pickle=False)
    cols = list(extra["label_columns"])
    category, error_type, rollout = extra["category"], extra["error_type"], data["rollout"]
    slow, immediate = extra["Y"][:, cols.index("slow_recovery")] == 1, extra["Y"][:, cols.index("immediate_error")] == 1
    rows = np.where((data["split"] == args.split) & (data["outcome_mask"] == 1))[0]
    y = data["outcome"][rows].astype(int)
    cat, err, sl, im, ro = category[rows], error_type[rows], slow[rows], immediate[rows], rollout[rows]
    tracked = np.isin(cat, TRACKED)

    results = []
    for run in args.runs:
        p, _, config, _ = ev3.score_run(run, data, rows, args.device)
        t = float(config["threshold"])
        pred = p >= t
        r = {"run": run.name, "group": re.sub(r"^\d{8}-\d{6}_|_seed\d+$", "", run.name), "threshold": t,
             "all": metrics(y, p, t), "tracked": metrics(y[tracked], p[tracked], t), "without_slow": metrics(y[~sl], p[~sl], t),
             "recall_prolonged": float(pred[(y == 1) & ~im].mean()) if ((y == 1) & ~im).any() else float("nan"),
             "recall_immediate": float(pred[(y == 1) & im].mean()) if ((y == 1) & im).any() else float("nan"),
             "recall_slow": float(pred[(y == 1) & sl].mean()) if ((y == 1) & sl).any() else float("nan"), "per_category": {}, "per_error": {}}
        for c in l5.CATEGORIES:
            s = cat == c
            r["per_category"][c] = {"positives": int(y[s].sum()), "negatives": int((y[s] == 0).sum()),
                                    "recall": float(pred[s & (y == 1)].mean()) if (s & (y == 1)).any() else float("nan"),
                                    "false_alarm": float(pred[s & (y == 0)].mean()) if (s & (y == 0)).any() else float("nan")}
        for e in l5.ERROR_TYPES:
            s = (err == e) & (y == 1)
            if s.any():
                r["per_error"][e] = {"positives": int(s.sum()), "recall": float(pred[s].mean())}
        problem = {k for k in set(ro) if y[ro == k].any()}
        r["problem_trajectories"] = len(problem)
        r["problem_detected"] = sum(bool(pred[(ro == k) & (y == 1)].any()) for k in problem)
        clean = set(ro) - problem
        r["clean_trajectories"] = len(clean)
        r["clean_flagged"] = sum(bool(pred[ro == k].any()) for k in clean)
        results.append(r)

    groups = defaultdict(list)
    for r in results:
        groups[r["group"]].append(r)

    def mean(rs, f):
        v = [f(r) for r in rs]
        v = [x for x in v if x == x]
        return float(np.mean(v)) if v else float("nan")

    L = [f"# Evaluation on split {args.split} of {args.dataset.name}", "",
         f"{len(rows)} usable windows, {int(y.sum())} positive ({int(((y == 1) & im).sum())} immediate errors, {int(((y == 1) & ~im).sum())} without progress, "
         f"of which {int(((y == 1) & sl).sum())} slow recoveries); tracked categories: {int(tracked.sum())} windows, {int(y[tracked].sum())} positive. "
         "Means over the seeds of each group; every run at its own validation threshold.", "",
         "| Group | Seeds | AP all | AUROC all | AP tracked | AP without slow recoveries | Precision / recall | Flagged | Recall no-progress / immediate / slow | Problem trajectories detected | Problem-free trajectories flagged |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        L.append(f"| {g} | {len(rs)} | {mean(rs, lambda r: r['all']['ap']):.3f} | {mean(rs, lambda r: r['all']['auroc']):.3f} | {mean(rs, lambda r: r['tracked']['ap']):.3f} | "
                 f"{mean(rs, lambda r: r['without_slow']['ap']):.3f} | {mean(rs, lambda r: r['all']['precision']):.2f} / {mean(rs, lambda r: r['all']['recall']):.2f} | "
                 f"{100 * mean(rs, lambda r: r['all']['flagged']):.0f} % | {mean(rs, lambda r: r['recall_prolonged']):.2f} / {mean(rs, lambda r: r['recall_immediate']):.2f} / "
                 f"{mean(rs, lambda r: r['recall_slow']):.2f} | {mean(rs, lambda r: r['problem_detected']):.1f} of {rs[0]['problem_trajectories']} | "
                 f"{mean(rs, lambda r: r['clean_flagged']):.1f} of {rs[0]['clean_trajectories']} |")
    L += ["", "## Recall / false-alarm share per category (mean over seeds)", "",
          "| Group | " + " | ".join(f"{c} (+{results[0]['per_category'][c]['positives']} / -{results[0]['per_category'][c]['negatives']})" for c in l5.CATEGORIES) + " |",
          "|---|" + "---|" * len(l5.CATEGORIES)]
    for g, rs in groups.items():
        L.append(f"| {g} | " + " | ".join(f"{mean(rs, lambda r: r['per_category'][c]['recall']):.2f} / {mean(rs, lambda r: r['per_category'][c]['false_alarm']):.2f}"
                                           for c in l5.CATEGORIES) + " |")
    errs = sorted({e for r in results for e in r["per_error"]})
    if errs:
        L += ["", "## Recall per immediate-error type (mean over seeds)", "",
              "| Group | " + " | ".join(f"{e} ({results[0]['per_error'].get(e, {}).get('positives', 0)})" for e in errs) + " |", "|---|" + "---|" * len(errs)]
        for g, rs in groups.items():
            L.append(f"| {g} | " + " | ".join(f"{mean(rs, lambda r: r['per_error'].get(e, {}).get('recall', float('nan'))):.2f}" for e in errs) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    out = args.out or HERE / "evaluation" / f"{args.split}_{args.dataset.stem}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text)
    out.with_suffix(".json").write_text(json.dumps({"dataset": str(args.dataset), "split": args.split, "runs": results}, indent=1))


if __name__ == "__main__":
    main()
