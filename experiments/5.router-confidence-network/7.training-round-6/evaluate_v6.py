#!/usr/bin/env python3
"""Evaluate round 6 runs per mechanism: detection, false alarms and detection delay, on one split of a round 6 dataset.

Every run (``train_r3.py`` folder) scores the split's windows with its best checkpoint (``evaluate.score_run`` of round
3, unchanged) and is judged at its own threshold, chosen on validation by ``train_r3.py``. Per mechanism:

* **windows** (the round 6 rows of the mechanism): average precision, AUROC, recall on the problematic windows (all,
  immediate errors, prolonged no-progress), false-alarm share on the acceptable windows;
* **instances** (retry chains or placement episodes holding round 6 rows): problematic instances (at least one
  problematic window) detected when at least one of their windows is flagged; acceptable instances (only acceptable
  windows) falsely alarmed when one of their windows is flagged;
* **detection delay** of a detected problematic instance: steps from the instance onset (grasp retry: the first
  observed failure; placement loop: the first confirmed lift) to the first step of the first flagged window, and the
  number of the instance's windows decided before it. A negative delay is a flag on a window that starts before the
  onset (the decision to close that then fails);
* **side measure**: the share of the split's other usable v5.0 windows (outside both mechanisms) that is flagged.

Means and standard deviations over the seeds of each run group. Evaluating ``test`` or ``final`` is refused without
``--held-out``.

    .venv/bin/python 7.training-round-6/evaluate_v6.py --dataset 7.training-round-6/dataset_v6_grasp.npz --split val --runs 7.training-round-6/train_runs/*_r6grasp_*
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
import audit_mechanisms as am  # noqa: E402
import evaluate as ev3  # noqa: E402  (round 3: score_run and the v3 loader)


def ap_auroc(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if 0 < y.sum() < len(y):
        return float(average_precision_score(y, p)), float(roc_auc_score(y, p))
    return float("nan"), float("nan")


def share(mask: np.ndarray) -> float:
    return float(mask.mean()) if len(mask) else float("nan")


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
    f = np.load(args.dataset, allow_pickle=False)
    cols = list(f["label_columns"])
    col = lambda c: f["Y"][:, cols.index(c)]  # noqa: E731
    mech_tag, role = f["mechanism_v6"], f["role_v6"]
    mech = np.asarray([am.mechanism_of(t) for t in mech_tag])
    mask_v5, inst, onset, imm, pro = col("outcome_mask_v5") == 1, col("instance_v6").astype(int), col("onset_v6").astype(int), col("immediate_error") == 1, col("prolonged") == 1
    in_split = data["split"] == args.split
    rows6 = np.where(in_split & (data["outcome_mask"] == 1))[0]
    mechs = [m for m in am.MECH if (mech[rows6] == m).any()]
    outside = np.where(in_split & mask_v5 & (mech == ""))[0]
    score_rows = np.concatenate([rows6, outside])
    y_all, idx_all, rollout = data["outcome"].astype(int), data["index"].astype(int), data["rollout"]

    results = []
    for run in args.runs:
        p_rows, _, config, _ = ev3.score_run(run, data, score_rows, args.device)
        p = dict(zip(score_rows.tolist(), p_rows.tolist()))
        t = float(config["threshold"])
        r = {"run": run.name, "group": re.sub(r"^\d{8}-\d{6}_|_seed\d+$", "", run.name), "model": config.get("model"), "threshold": t,
             "threshold_rule": config.get("threshold_rule"), "mechanisms": {}}
        for m in mechs:
            rs = rows6[mech[rows6] == m]
            y, s = y_all[rs], np.asarray([p[k] for k in rs])
            flag = s >= t
            ap, auroc = ap_auroc(y, s)
            pos, neg = y == 1, y == 0
            inst_rows = defaultdict(list)
            for k, fl in zip(rs, flag):
                inst_rows[(rollout[k], inst[k])].append((idx_all[k], int(y_all[k]), bool(fl), int(onset[k])))
            prob_inst = {k: v for k, v in inst_rows.items() if any(lab for _, lab, _, _ in v)}
            acc_inst = {k: v for k, v in inst_rows.items() if not any(lab for _, lab, _, _ in v)}
            delays, before = [], []
            for v in prob_inst.values():
                v = sorted(v)
                first = next((j for j, (_, _, fl, _) in enumerate(v) if fl), None)
                if first is not None:
                    delays.append(int(v[first][0] - v[first][3]))
                    before.append(first)
            r["mechanisms"][m] = {
                "windows": int(len(rs)), "problematic": int(pos.sum()), "acceptable": int(neg.sum()), "ap": ap, "auroc": auroc,
                "recall": share(flag[pos]), "recall_immediate": share(flag[pos & imm[rs]]), "recall_prolonged": share(flag[pos & pro[rs]]),
                "false_alarm": share(flag[neg]), "flagged": share(flag),
                "problem_instances": len(prob_inst), "problem_instances_detected": int(sum(any(fl for _, _, fl, _ in v) for v in prob_inst.values())),
                "acceptable_instances": len(acc_inst), "acceptable_instances_alarmed": int(sum(any(fl for _, _, fl, _ in v) for v in acc_inst.values())),
                "delay_steps": delays, "delay_median": float(np.median(delays)) if delays else float("nan"),
                "windows_before_first_flag_mean": float(np.mean(before)) if before else float("nan")}
        so = np.asarray([p[k] for k in outside]) >= t if len(outside) else np.zeros(0, bool)
        r["outside"] = {"windows": int(len(outside)), "flagged": share(so), "flagged_negative": share(so[y_all[outside] == 0]) if len(outside) else float("nan"),
                        "flagged_positive": share(so[y_all[outside] == 1]) if len(outside) else float("nan")}
        results.append(r)

    groups = defaultdict(list)
    for r in results:
        groups[r["group"]].append(r)

    def ms(rs, fn, pct=False, digits=2):
        v = [fn(r) for r in rs]
        v = [x for x in v if x == x]
        if not v:
            return "n/a"
        k = 100 if pct else 1
        return f"{k * np.mean(v):.{0 if pct else digits}f} ± {k * np.std(v):.{0 if pct else digits}f}" + (" %" if pct else "")

    L = [f"# Round 6 evaluation on split {args.split} of {args.dataset.name}", "",
         f"Runs at their own validation-chosen thresholds; mean ± standard deviation over the seeds of each group. "
         f"Side measure: {len(outside)} usable v5.0 windows outside both mechanisms.", ""]
    for m in mechs:
        r0 = results[0]["mechanisms"][m]
        L += [f"## {m}: {r0['windows']} windows ({r0['problematic']} problematic, {r0['acceptable']} acceptable), "
              f"{r0['problem_instances']} problematic and {r0['acceptable_instances']} acceptable instances", "",
              "| Group | Seeds | AP | AUROC | Recall (immediate / prolonged) | False alarms on acceptable windows | Problem instances detected | "
              "Acceptable instances alarmed | Delay, median steps from onset | Windows before the first flag | Flagged outside the mechanisms |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for g, rs in groups.items():
            L.append(f"| {g} | {len(rs)} | {ms(rs, lambda r: r['mechanisms'][m]['ap'])} | {ms(rs, lambda r: r['mechanisms'][m]['auroc'])} | "
                     f"{ms(rs, lambda r: r['mechanisms'][m]['recall'], True)} ({ms(rs, lambda r: r['mechanisms'][m]['recall_immediate'], True)} / "
                     f"{ms(rs, lambda r: r['mechanisms'][m]['recall_prolonged'], True)}) | {ms(rs, lambda r: r['mechanisms'][m]['false_alarm'], True)} | "
                     f"{ms(rs, lambda r: r['mechanisms'][m]['problem_instances_detected'], digits=1)} of {r0['problem_instances']} | "
                     f"{ms(rs, lambda r: r['mechanisms'][m]['acceptable_instances_alarmed'], digits=1)} of {r0['acceptable_instances']} | "
                     f"{ms(rs, lambda r: r['mechanisms'][m]['delay_median'], digits=1)} | {ms(rs, lambda r: r['mechanisms'][m]['windows_before_first_flag_mean'], digits=2)} | "
                     f"{ms(rs, lambda r: r['outside']['flagged'], True)} |")
        L += ["", "Per run: " + "; ".join(f"{r['run'].split('_', 1)[1]} AP {r['mechanisms'][m]['ap']:.3f}, threshold {r['threshold']:.2f}, recall "
                                         f"{100 * r['mechanisms'][m]['recall']:.0f} %, false alarms {100 * r['mechanisms'][m]['false_alarm']:.0f} %, "
                                         f"delays {r['mechanisms'][m]['delay_steps']}" for r in results), ""]
    text = "\n".join(L) + "\n"
    print(text)
    out = args.out or HERE / "evaluation" / f"{args.split}_{args.dataset.stem}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text)
    out.with_suffix(".json").write_text(json.dumps({"dataset": str(args.dataset), "split": args.split, "runs": results}, indent=1))


if __name__ == "__main__":
    main()
