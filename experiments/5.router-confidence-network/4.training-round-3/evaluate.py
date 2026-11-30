"""Evaluate round 3 and round 4 runs and the baselines on identical decision points of a v3 dataset.

For every method the same eligible rows are scored: the rows of the chosen split whose target is usable (``outcome_mask``
for the intervention proxy, every row for the rule flag). Methods:

* the trained runs given with ``--runs`` (round 3 ``mlp``, the hand-summary ``mlp_hist``, round 4 ``gru``); several seeds of
  one configuration are reported one by one and as a mean;
* a logistic regression on the same standardized v3 features (balanced class weights), fitted on the training rows;
* the direct geometric check: the rule-disagreement flag itself as the intervention decision;
* the simple progress monitor: intervene when the steps since the last causal progress event reach k, with k chosen on
  the validation split (recall target, then F2);
* the legacy round 2 network, when ``--legacy`` names its run: it reads schema v1, so its features are built from the
  same states with the old step ladder (the router answered the new questions; the step probabilities of the old
  options are therefore empty), a caveat the report states.

Reported per method: precision, recall, F1, false alarms, missed events, average precision, AUROC, confusion matrix,
flagged fraction, at the run's validation-chosen threshold (and at 0.5); the breakdown per scene kind, driver, outcome
class of the rollout, stage and plan; failure-event detection (an event = a maximal run of consecutive positive rows of
one rollout; detected when any row of it is flagged; delay = rows from its start to the first flag), false interventions
on rows inside successful recoveries (negative rows after an injection or a hold loss in a rollout that completed
stably), calibration (ECE, Brier), the yaw head against the geometric target, and the inference latency per row.
Rollouts and episodes are the independent units: the counts of rollouts and episodes are given with every number.

    .venv/bin/python 4.training-round-3/evaluate.py --dataset 4.training-round-3/dataset_v3.npz --split test \\
        --runs 4.training-round-3/train_runs/*_r3_seed* 5.training-round-4/train_runs/*_r4_seed* --out 4.training-round-3/evaluation/test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NET_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(NET_DIR))
import confidence_net as cn  # noqa: E402
import history_net as hn  # noqa: E402
from train_r3 import (HIST_SUMMARY_COLUMNS, calibration, choose_threshold, flag_metrics, hist_summary_features, history_items,  # noqa: E402
                      load_dataset_v3, target_arrays, windows, yaw_metrics)

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def fmt(v, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def events_of(data: dict, rows: np.ndarray, y: np.ndarray) -> list[dict]:
    """Maximal runs of consecutive positive rows inside one rollout, in row order."""
    order = np.lexsort((data["step"][rows], data["rollout"][rows]))
    rows_o, y_o = rows[order], y[order]
    events, cur = [], None
    for k, r in enumerate(rows_o):
        if y_o[k] == 1 and (cur is None or data["rollout"][r] != cur["rollout"] or k != cur["last_k"] + 1):
            if cur is not None:
                events.append(cur)
            cur = {"rollout": data["rollout"][r], "rows": [int(r)], "last_k": k, "start_step": int(data["step"][r])}
        elif y_o[k] == 1:
            cur["rows"].append(int(r))
            cur["last_k"] = k
    if cur is not None:
        events.append(cur)
    return events


def event_detection(events: list[dict], flagged: dict[int, bool]) -> dict:
    detected, delays = 0, []
    for ev in events:
        hits = [i for i, r in enumerate(ev["rows"]) if flagged.get(r)]
        if hits:
            detected += 1
            delays.append(hits[0])
    return {"events": len(events), "detected": detected, "rate": detected / len(events) if events else float("nan"),
            "delay_mean_rows": float(np.mean(delays)) if delays else float("nan"), "delay_median_rows": float(np.median(delays)) if delays else float("nan"),
            "rollouts_with_events": len(set(e["rollout"] for e in events))}


def recovery_rows(data: dict, rows: np.ndarray) -> np.ndarray:
    """Rows inside a successful recovery: negatives of stably completed rollouts after an injection or a hold loss."""
    out = np.zeros(len(rows), dtype=bool)
    for k, r in enumerate(rows):
        if data["outcome_class"][r] != "completed_stable" or data["outcome"][r] != 0 or data["outcome_mask"][r] != 1:
            continue
        if data["hold_losses_so_far"][r] > 0 or data["grasp_attempts_so_far"][r] > 1:
            out[k] = True
    return out


def group_breakdown(keys: np.ndarray, y: np.ndarray, pred: np.ndarray, rollouts: np.ndarray) -> list[dict]:
    out = []
    for key in sorted(set(keys.tolist()), key=str):
        sel = keys == key
        pos = y[sel] == 1
        fl = pred[sel] == 1
        out.append({"key": str(key), "n": int(sel.sum()), "rollouts": int(len(set(rollouts[sel]))), "n_pos": int(pos.sum()), "flagged": int(fl.sum()),
                    "recall": float((fl & pos).sum() / pos.sum()) if pos.sum() else float("nan"), "false_alarms": int((fl & ~pos).sum()),
                    "precision": float((fl & pos).sum() / fl.sum()) if fl.sum() else float("nan")})
    return out


def score_run(run_dir: Path, data: dict, rows: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, dict, float]:
    config = json.loads((run_dir / "config.json").read_text())
    t0 = time.perf_counter()
    if config.get("model") == "gru":
        pred = hn.HistoryPredictor(run_dir, device)
        win, lengths = windows(data, history_items(data), rows, pred.history_len)
        p, yaw = pred.predict_many(data["X"][rows], win, lengths)
    elif config.get("model") == "mlp_hist":
        sc = json.loads((run_dir / "scaler.json").read_text())
        x = np.concatenate([data["X"][rows], hist_summary_features(data)[rows]], axis=1)
        x = ((x - np.asarray(sc["mean"], np.float32)) / np.asarray(sc["std"], np.float32)).astype(np.float32)
        import torch

        model = cn.ConfidenceNet(x.shape[1], tuple(config["hidden"]), config["dropout"])
        model.load_state_dict(torch.load(run_dir / "checkpoint_best.pt", map_location=device)["model"])
        model.eval()
        with torch.no_grad():
            logit, yaw_t = model(torch.from_numpy(x))
        p, yaw = torch.sigmoid(logit).numpy(), yaw_t.numpy()
    else:
        pred = cn.Predictor(run_dir, device)
        p, yaw = pred.predict_many(data["X"][rows])
    latency_ms = 1000 * (time.perf_counter() - t0) / max(1, len(rows))
    return p, yaw, config, latency_ms


def legacy_features(data: dict, rows: np.ndarray) -> np.ndarray:
    """Schema v1 features from the stored v3 rows: the shared columns are copied, the old step probabilities stay 0."""
    v1, v3 = cn.SCHEMAS["v1"], cn.SCHEMAS["v3"]
    out = np.zeros((len(rows), v1.n), dtype=np.float32)
    pos3 = {n: i for i, n in enumerate(v3.names)}
    for j, name in enumerate(v1.names):
        if name in pos3:
            out[:, j] = data["X"][rows, pos3[name]]
    # the 2 cm option exists in both ladders; copy its probability
    for ax in "XYZ":
        out[:, v1.names.index(f"move_p_step_{ax}_2cm")] = data["X"][rows, pos3[f"move_p_step_{ax}_2cm"]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--target", default="outcome", choices=["outcome", "rule_flag"])
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="training run folders (rounds 3 and 4, any model)")
    parser.add_argument("--legacy", type=Path, default=None, help="a round 1 or 2 run folder (schema v1), scored with the caveat of the docstring")
    parser.add_argument("--out", type=Path, required=True, help="output prefix: <out>.json and <out>.md")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    data = load_dataset_v3(args.dataset)
    y_all, usable = target_arrays(data, args.target)
    rows = np.where((data["split"] == args.split) & usable)[0]
    tr = np.where((data["split"] == "train") & usable)[0]
    va = np.where((data["split"] == "val") & usable)[0]
    if len(rows) == 0:
        raise SystemExit(f"no usable rows in split {args.split!r} for target {args.target}")
    y = y_all[rows]
    rollouts = data["rollout"][rows]
    n_rollouts, n_episodes = len(set(rollouts)), len(set(int(x) for e in set(data["episodes"][rows]) for x in e.split("-")))
    events = events_of(data, rows, y)
    rec_rows = recovery_rows(data, rows)
    result: dict = {"dataset": str(args.dataset), "sha256": data["sha256"], "split": args.split, "target": args.target, "label_params": data["label_params"],
                    "n_rows": int(len(rows)), "n_pos": int(y.sum()), "n_rollouts": n_rollouts, "n_episodes": n_episodes, "n_events": len(events),
                    "n_recovery_rows": int(rec_rows.sum()), "methods": {}}

    def report(name: str, p: np.ndarray, threshold: float, note: str, yaw: np.ndarray | None = None, latency_ms: float | None = None, config: dict | None = None) -> None:
        pred = (p >= threshold).astype(int)
        flagged = {int(r): bool(pred[k]) for k, r in enumerate(rows)}
        m = {"threshold": threshold, "note": note, "at_threshold": flag_metrics(y, p, threshold), "at_0.5": flag_metrics(y, p, 0.5),
             "sweep": [{"threshold": t, **{k: v for k, v in flag_metrics(y, p, t).items() if k in ("precision", "recall", "escalation", "f1", "fp", "fn")}} for t in THRESHOLDS],
             "event_detection": event_detection(events, flagged),
             "false_interventions_in_recoveries": {"n_rows": int(rec_rows.sum()), "flagged": int((pred[rec_rows] == 1).sum()),
                                                   "rollouts": int(len(set(rollouts[rec_rows]))) if rec_rows.any() else 0},
             "calibration": calibration(y, p), "latency_ms_per_row": latency_ms,
             "by_kind": group_breakdown(data["kind"][rows], y, pred, rollouts), "by_driver": group_breakdown(data["driver"][rows], y, pred, rollouts),
             "by_outcome_class": group_breakdown(data["outcome_class"][rows], y, pred, rollouts), "by_stage": group_breakdown(data["stage"][rows], y, pred, rollouts),
             "by_plan": group_breakdown(data["plan"][rows], y, pred, rollouts), "by_executed_by": group_breakdown(data["executed_by"][rows], y, pred, rollouts)}
        if yaw is not None:
            m["yaw"] = yaw_metrics(data["yaw_target"][rows], yaw, data["yaw_mask"][rows], data["yaw_gain_deg"])
        if config is not None:
            m["config"] = {k: config.get(k) for k in ("model", "target", "seed", "best_epoch", "threshold_rule", "n_params", "history_len", "gru_hidden", "dataset_sha256")}
        result["methods"][name] = m

    # trained runs
    for run_dir in args.runs:
        p, yaw, config, lat = score_run(run_dir, data, rows, args.device)
        report(run_dir.name, p, float(config.get("threshold", 0.5)), f"{config.get('model')} on target {config.get('target')}, threshold chosen on validation ({config.get('threshold_rule')})",
               yaw, lat, config)
    # means over seeds of one configuration
    groups: dict[str, list[str]] = defaultdict(list)
    for name in list(result["methods"]):
        base = name.split("_seed")[0].split("_", 1)[-1] if "_seed" in name else None
        if base:
            groups[base].append(name)
    for base, names in groups.items():
        if len(names) > 1:
            keys = ("precision", "recall", "f1", "ap", "auroc", "escalation")
            result["methods"][f"mean[{base}]"] = {"threshold": None, "note": f"mean over {len(names)} seeds: {names}",
                                                  "at_threshold": {k: float(np.nanmean([result["methods"][n]["at_threshold"][k] for n in names])) for k in keys},
                                                  "at_threshold_std": {k: float(np.nanstd([result["methods"][n]["at_threshold"][k] for n in names])) for k in keys},
                                                  "event_detection": {"rate": float(np.nanmean([result["methods"][n]["event_detection"]["rate"] for n in names])),
                                                                      "delay_mean_rows": float(np.nanmean([result["methods"][n]["event_detection"]["delay_mean_rows"] for n in names]))},
                                                  "false_interventions_in_recoveries": {"flagged": float(np.mean([result["methods"][n]["false_interventions_in_recoveries"]["flagged"] for n in names]))},
                                                  "calibration": {"ece": float(np.mean([result["methods"][n]["calibration"]["ece"] for n in names])),
                                                                  "brier": float(np.mean([result["methods"][n]["calibration"]["brier"] for n in names]))},
                                                  "yaw": {"mae_deg": float(np.mean([result["methods"][n].get("yaw", {}).get("mae_deg", np.nan) for n in names]))}}
    # logistic regression
    from sklearn.linear_model import LogisticRegression

    if y_all[tr].sum() > 0:
        scaler = cn.Scaler.fit(data["X"][tr], "v3")
        lr = LogisticRegression(class_weight="balanced", max_iter=5000, C=1.0)
        lr.fit(scaler.transform(data["X"][tr]), y_all[tr])
        p_val = lr.predict_proba(scaler.transform(data["X"][va]))[:, 1] if len(va) else np.zeros(0)
        t_lr, rule_lr = choose_threshold(y_all[va], p_val, 0.9) if len(va) and y_all[va].sum() else (0.5, "default")
        t0 = time.perf_counter()
        p_lr = lr.predict_proba(scaler.transform(data["X"][rows]))[:, 1]
        report("logistic_regression", p_lr, t_lr, f"balanced class weights, C 1.0, fitted on the training rows; threshold {rule_lr}", latency_ms=1000 * (time.perf_counter() - t0) / len(rows))
    # direct geometric check: the rule flag
    report("rule_flag_check", data["rule_flag"][rows].astype(float), 0.5, "intervene when the rules disagree with the router (direct geometric check)")
    # simple progress monitor
    since = data["steps_since_progress"]
    best_k, best_rule = None, ""
    if len(va) and y_all[va].sum():
        cands = []
        for k in range(2, 41):
            m = flag_metrics(y_all[va], (since[va] >= k).astype(float), 0.5)
            cands.append((k, m["recall"], m["precision"]))
        reaching = [c for c in cands if c[1] >= 0.9]
        if reaching:
            best_k, best_rule = max(reaching, key=lambda c: c[0])[0], "largest k with validation recall >= 0.9"
        else:
            best_k = max(cands, key=lambda c: (5 * c[2] * c[1] / (4 * c[2] + c[1]) if (not np.isnan(c[2]) and (4 * c[2] + c[1])) else -1))[0]
            best_rule = "F2-optimal k"
    else:
        best_k, best_rule = 12, "default"
    report("progress_monitor", np.minimum(since[rows] / max(best_k, 1), 1.0).astype(float), 1.0, f"intervene when steps since the last progress event >= {best_k} ({best_rule})")
    # legacy network
    if args.legacy is not None:
        pred = cn.Predictor(args.legacy, args.device)
        p_leg, yaw_leg = pred.predict_many(legacy_features(data, rows))
        report(f"legacy[{args.legacy.name}]", p_leg, pred.threshold, "round 1/2 checkpoint (schema v1) on features rebuilt with the old ladder: the router answered the new "
               "questions, so the old step probabilities are empty except the shared 2 cm option; a caveated baseline, not a like-for-like comparison", yaw_leg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float))
    lines = [f"# Evaluation on the {args.split} split, target {args.target}", "",
             f"Dataset {args.dataset.name} (sha256 {data['sha256'][:16]}), label params {json.dumps(data['label_params'])}. "
             f"Eligible rows {len(rows)} ({int(y.sum())} positive) from {n_rollouts} rollouts and {n_episodes} episodes; {len(events)} failure events "
             f"(maximal runs of positive rows, in {len(set(e['rollout'] for e in events))} rollouts); {int(rec_rows.sum())} rows inside successful recoveries.", "",
             "| Method | Threshold | Precision | Recall | F1 | AP | AUROC | Flagged | tp | fp | fn | tn | Events detected | Delay (rows) | False interventions in recoveries | ECE | Brier | Yaw MAE deg | ms/row |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in result["methods"].items():
        a = m["at_threshold"]
        ev, fi, cal = m["event_detection"], m["false_interventions_in_recoveries"], m["calibration"]
        yaw_mae = m.get("yaw", {}).get("mae_deg")
        lines.append(f"| {name} | {fmt(m['threshold'], 2)} | {fmt(a.get('precision'))} | {fmt(a.get('recall'))} | {fmt(a.get('f1'))} | {fmt(a.get('ap'))} | {fmt(a.get('auroc'))} | "
                     f"{fmt(a.get('escalation'))} | {a.get('tp', '-')} | {a.get('fp', '-')} | {a.get('fn', '-')} | {a.get('tn', '-')} | "
                     f"{fmt(ev.get('detected', ev.get('rate')), 2)}{'/' + str(ev['events']) if 'events' in ev else ''} | {fmt(ev.get('delay_mean_rows'), 1)} | "
                     f"{fmt(fi.get('flagged'), 1)}/{fi.get('n_rows', int(rec_rows.sum()))} | {fmt(cal.get('ece'))} | {fmt(cal.get('brier'))} | {fmt(yaw_mae, 2)} | {fmt(m.get('latency_ms_per_row'), 2)} |")
    for group, title in (("by_kind", "scene kind"), ("by_driver", "driver"), ("by_outcome_class", "rollout outcome class"), ("by_stage", "stage"), ("by_plan", "plan")):
        lines += ["", f"## Breakdown by {title} (at each method's threshold)", ""]
        for name, m in result["methods"].items():
            if group not in m:
                continue
            lines += [f"**{name}**", "", "| Key | Rows | Rollouts | Positive | Flagged | Recall | Precision | False alarms |", "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {b['key']} | {b['n']} | {b['rollouts']} | {b['n_pos']} | {b['flagged']} | {fmt(b['recall'], 2)} | {fmt(b['precision'], 2)} | {b['false_alarms']} |" for b in m[group]]
            lines.append("")
    lines += ["## Threshold sweep", ""]
    for name, m in result["methods"].items():
        if "sweep" not in m:
            continue
        lines += [f"**{name}**", "", "| Threshold | Precision | Recall | F1 | Flagged | fp | fn |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {s['threshold']} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} | {fmt(s['escalation'])} | {s['fp']} | {s['fn']} |" for s in m["sweep"]]
        lines.append("")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"\nwrote {args.out.with_suffix('.json')} and .md")


if __name__ == "__main__":
    main()
