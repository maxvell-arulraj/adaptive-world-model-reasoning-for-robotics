"""Train the round 3 network (and, through 5.training-round-4/train_gru.py, the round 4 network) on a v3 dataset.

Models (``--model``):

* ``mlp``: round 3, the current-state network of rounds 1 and 2 (trunk 128, 64; flag head; yaw head) on the 71 features
  of schema v3: the current state, the task context, the router's proposal and its probabilities. No history.
* ``mlp_hist``: the same network with four hand-designed causal history summaries appended (steps since the last
  progress event, grasp attempts so far, steps in the current stage, hold losses so far): the compact baseline that says
  what a memory buys over summaries written by hand.
* ``gru``: round 4, ``history_net.HistoryGRUNet``: a GRU over the last ``--history-len`` observations and executed actions
  of the rollout, its summary concatenated with the current features into the decision network; the yaw trunk reads the
  current features only.

Targets (``--target``): ``outcome`` (the intervention proxy of LABELS_v3.md, rows with ``outcome_mask`` = 0 excluded from
the loss and the metrics) or ``rule_flag`` (the rule-disagreement label of rounds 1 and 2, every row). The primary
comparison of rounds 3 and 4 uses ``outcome``.

Recipe: standardized inputs (scaler fitted on the training rows only; the history scaler on the training rollouts'
items), weighted binary cross entropy on the intervention logit (positive weight = weighted negatives / positives of the
training split) plus the Huber yaw loss on open-finger rows, AdamW, cosine schedule with warm-up, gradient clipping, early
stopping on the validation average precision, best and last checkpoints. Each row carries a rollout weight
min(1, cap / rows of its rollout) so that one long stalled rollout cannot dominate through hundreds of nearly identical
rows. After training the decision threshold is chosen on the validation split: the smallest threshold whose recall
reaches ``--target-recall``, or the F2-optimal threshold when none does; the calibration of the scores (reliability bins,
expected calibration error, Brier score) is measured on validation and stored, because a class-weighted sigmoid is not
a calibrated probability.

Outputs in the run folder: config.json (schema, target, threshold and its rule, dataset hash, seeds, episodes of each
split, selection criterion), scaler.json (and history_scaler.json), checkpoint_best.pt, checkpoint_last.pt,
telemetry.{csv,json}, curves.png, calibration_val.json, train.log.

    .venv/bin/python 4.training-round-3/train_r3.py --dataset 4.training-round-3/dataset_v3.npz --name r3 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
NET_DIR = HERE.parent
sys.path.insert(0, str(NET_DIR))
import confidence_net as cn  # noqa: E402
import history_net as hn  # noqa: E402


def _round1_module():
    """The round 1 training module (metrics and telemetry curves), loaded by file path under its own name."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_round1", NET_DIR / "2.training-round-1" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_r1 = _round1_module()
flag_metrics, gpu_stats, plot_curves, yaw_metrics = _r1.flag_metrics, _r1.gpu_stats, _r1.plot_curves, _r1.yaw_metrics

HIST_SUMMARY_COLUMNS = ["steps_since_progress", "grasp_attempts_so_far", "steps_in_stage", "hold_losses_so_far"]
SPLIT_ORDER = ["train", "val", "test", "final"]


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_dataset_v3(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    schema = cn.check_schema(str(d["schema"]) if "schema" in d.files else None, "v3", f"dataset {path}")
    if list(d["feature_names"]) != schema.names:
        raise cn.SchemaMismatch(f"feature list of {path} differs from schema v3")
    cols = list(d["label_columns"])
    out = {"X": d["X"].astype(np.float32), "feature_names": [str(x) for x in d["feature_names"]], "schema": schema, "sha256": str(d["sha256"]),
           "label_params": json.loads(str(d["label_params"])), "yaw_gain_deg": float(d["yaw_gain_deg"]),
           "seq_obs": d["seq_obs"], "seq_act": d["seq_act"], "seq_offset": d["seq_offset"], "seq_len": d["seq_len"], "seq_index": d["seq_index"]}
    for i, c in enumerate(cols):
        out[c] = d["Y"][:, i]
    for c in ("rollout", "split", "kind", "episodes", "driver", "plan", "severity", "step", "index", "phase", "fingers", "router_action", "router_p",
              "executed_by", "injection_active", "stage", "global_stage", "outcome_reason", "window_cut_by", "outcome_class", "stable_success", "stop_reason", "cube"):
        out[c] = d[c]
    out["n"] = len(out["X"])
    return out


def target_arrays(data: dict, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(label, usable mask) of the chosen target."""
    if target == "outcome":
        return data["outcome"].astype(np.float32), data["outcome_mask"].astype(bool)
    if target == "rule_flag":
        return data["rule_flag"].astype(np.float32), np.ones(data["n"], dtype=bool)
    raise ValueError(target)


def history_items(data: dict) -> np.ndarray:
    return np.concatenate([data["seq_obs"], data["seq_act"]], axis=1).astype(np.float32)


def windows(data: dict, items: np.ndarray, rows: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """History windows of the given rows: items of the same rollout before the decision, right-padded, with lengths."""
    out = np.zeros((len(rows), length, items.shape[1]), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int64)
    for k, r in enumerate(rows):
        si, idx = int(data["seq_index"][r]), int(data["index"][r])
        off, n = int(data["seq_offset"][si]), int(data["seq_len"][si])
        assert idx < n, (r, idx, n)
        seq = items[off: off + n]
        out[k], lengths[k] = hn.window_of(seq, idx, length)
    return out, lengths


def rollout_weights(data: dict, cap: int) -> np.ndarray:
    ids, counts = np.unique(data["rollout"], return_counts=True)
    per = dict(zip(ids, counts))
    return np.asarray([min(1.0, cap / per[r]) for r in data["rollout"]], dtype=np.float32)


def hist_summary_features(data: dict) -> np.ndarray:
    return np.stack([data[c] for c in HIST_SUMMARY_COLUMNS], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Threshold and calibration (validation only)
# ---------------------------------------------------------------------------------------------
def choose_threshold(y: np.ndarray, p: np.ndarray, target_recall: float) -> tuple[float, str]:
    grid = np.round(np.linspace(0.02, 0.98, 97), 2)
    reaching = [t for t in grid if flag_metrics(y, p, float(t))["recall"] >= target_recall]
    if reaching:
        return float(max(reaching)), f"largest threshold with validation recall >= {target_recall}"
    best_t, best = 0.5, -1.0
    for t in grid:
        m = flag_metrics(y, p, float(t))
        if math.isnan(m["precision"]) or math.isnan(m["recall"]):
            continue
        f2 = 5 * m["precision"] * m["recall"] / (4 * m["precision"] + m["recall"]) if (4 * m["precision"] + m["recall"]) else 0.0
        if f2 > best:
            best_t, best = float(t), f2
    return best_t, "F2-optimal threshold (no threshold reached the target recall)"


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if sel.any():
            conf, acc = float(p[sel].mean()), float(y[sel].mean())
            ece += sel.mean() * abs(conf - acc)
            rows.append({"bin": [float(a), float(b)], "n": int(sel.sum()), "mean_score": conf, "positive_rate": acc})
    return {"bins": rows, "ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "n": int(len(y)), "positive_rate": float(y.mean()) if len(y) else float("nan")}


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
def build_model(args, n_features: int, n_item: int) -> nn.Module:
    if args.model == "gru":
        return hn.HistoryGRUNet(n_features, n_item, args.gru_hidden, args.gru_layers, tuple(args.hidden), args.dropout, tuple(args.hidden))
    return cn.ConfidenceNet(n_features, tuple(args.hidden), args.dropout)


def forward(model, args, x, hist, lengths):
    if args.model == "gru":
        return model(x, hist, lengths)
    return model(x)


def losses(model, args, x, hist, lengths, y, w, y_yaw, mask, pos_weight, yaw_weight):
    logit, yaw = forward(model, args, x, hist, lengths)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight, reduction="none")
    bce = (bce * w).sum() / w.sum() if w.sum() > 0 else bce.mean() * 0
    if mask.any():
        yaw_loss = nn.functional.smooth_l1_loss(yaw[mask], y_yaw[mask])
    else:
        yaw_loss = torch.zeros((), device=x.device)
    return bce + yaw_weight * yaw_loss, bce, yaw_loss, logit, yaw


def main(argv: list[str] | None = None, default_out: Path | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", default="r3")
    parser.add_argument("--out-dir", type=Path, default=default_out or HERE / "train_runs")
    parser.add_argument("--model", default="mlp", choices=["mlp", "mlp_hist", "gru"])
    parser.add_argument("--target", default="outcome", choices=["outcome", "rule_flag"])
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--gru-hidden", type=int, default=32)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--history-len", type=int, default=hn.HISTORY_LEN)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--select-metric", default="val_ap", choices=["val_ap", "val_loss"])
    parser.add_argument("--yaw-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=None, help="positive weight of the BCE (default: weighted negatives / positives of the training rows)")
    parser.add_argument("--rollout-cap", type=int, default=60, help="rows of one rollout beyond which its rows are down-weighted (weight = cap / rows)")
    parser.add_argument("--target-recall", type=float, default=0.9, help="validation recall the chosen threshold must reach")
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"{stamp}_{args.name}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "train.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    data = load_dataset_v3(args.dataset)
    y_all, usable = target_arrays(data, args.target)
    idx = {s: np.where((data["split"] == s) & usable)[0] for s in SPLIT_ORDER}
    weights = rollout_weights(data, args.rollout_cap)
    tr = idx["train"]
    w_pos, w_neg = float(weights[tr][y_all[tr] == 1].sum()), float(weights[tr][y_all[tr] == 0].sum())
    pos_weight_value = args.pos_weight if args.pos_weight is not None else (w_neg / w_pos if w_pos > 0 else 1.0)
    val_pos = int(y_all[idx["val"]].sum())
    select_metric = args.select_metric
    if select_metric == "val_ap" and val_pos < 2:
        select_metric = "val_loss"
        log(f"WARNING: the validation split holds {val_pos} positive(s); the selection metric falls back to val_loss")
    log(f"Round {'4' if args.model == 'gru' else '3'} training ({args.model}, target {args.target}), run {run_dir.name}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"dataset {args.dataset.name} (sha256 {data['sha256'][:16]}, label params {data['label_params']}): {data['n']} rows; usable for {args.target}: "
        + ", ".join(f"{s} {len(idx[s])} (positives {int(y_all[idx[s]].sum())})" for s in SPLIT_ORDER if len(idx[s])))
    log(f"pos_weight {pos_weight_value:.2f} (weighted train negatives {w_neg:.1f} / positives {w_pos:.1f}), rollout cap {args.rollout_cap}, "
        f"yaw weight {args.yaw_weight}, selection metric {select_metric}, device {device}")

    # features and scalers (training rows only)
    X = data["X"]
    if args.model == "mlp_hist":
        X = np.concatenate([X, hist_summary_features(data)], axis=1)
        feature_names = data["feature_names"] + HIST_SUMMARY_COLUMNS
    else:
        feature_names = list(data["feature_names"])
    mean, std = X[tr].mean(axis=0), X[tr].std(axis=0)
    binary = np.all((X[tr] == 0) | (X[tr] == 1), axis=0)
    mean[binary], std[binary] = 0.0, 1.0
    std[std < 1e-6] = 1.0
    if args.model == "mlp_hist":
        (run_dir / "scaler.json").write_text(json.dumps({"schema": "v3", "extra": HIST_SUMMARY_COLUMNS, "feature_names": feature_names,
                                                         "mean": mean.tolist(), "std": std.tolist()}, indent=1))
    else:
        scaler = cn.Scaler(mean, std, data["schema"])
        scaler.save(run_dir / "scaler.json")
    x_all = torch.from_numpy(((X - mean) / std).astype(np.float32)).to(device)
    hist_all = lengths_all = None
    n_item = 0
    if args.model == "gru":
        items = history_items(data)
        train_rollouts = np.unique(data["seq_index"][tr])
        train_items = np.concatenate([items[int(data["seq_offset"][s]): int(data["seq_offset"][s]) + int(data["seq_len"][s])] for s in train_rollouts])
        hscaler = hn.HistoryScaler.fit(train_items, hn.history_item_names())
        hscaler.save(run_dir / "history_scaler.json")
        win, lengths = windows(data, items, np.arange(data["n"]), args.history_len)
        hist_all = torch.from_numpy(hscaler.transform(win, lengths)).to(device)
        lengths_all = torch.from_numpy(lengths).to(device)
        n_item = items.shape[1]
        log(f"history: {args.history_len} items of {n_item} values; mean window length on train {float(lengths[tr].mean()):.1f}")
    y_t = torch.from_numpy(y_all).to(device)
    w_t = torch.from_numpy(weights).to(device)
    y_yaw_all = torch.from_numpy(data["yaw_target"].astype(np.float32)).to(device)
    mask_all = torch.from_numpy(data["yaw_mask"].astype(bool)).to(device)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)

    model = build_model(args, X.shape[1], n_item).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: {model}\nparameters: {n_params}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(tr) / args.batch_size)
    total_steps, warmup_steps = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    config = {"name": args.name, "round": 4 if args.model == "gru" else 3, "model": args.model, "target": args.target, "schema": "v3",
              "dataset": str(args.dataset), "dataset_sha256": data["sha256"], "label_params": data["label_params"],
              "hidden": args.hidden, "dropout": args.dropout, "gru_hidden": args.gru_hidden, "gru_layers": args.gru_layers, "history_len": args.history_len,
              "lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size, "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
              "patience": args.patience, "select_metric": select_metric, "yaw_weight": args.yaw_weight, "pos_weight": pos_weight_value,
              "rollout_cap": args.rollout_cap, "clip": args.clip, "seed": args.seed, "device": str(device), "n_features": int(X.shape[1]), "n_params": n_params,
              "threshold": cn.FLAG_THRESHOLD, "threshold_rule": "not chosen yet", "target_recall": args.target_recall, "yaw_gain_deg": data["yaw_gain_deg"],
              "feature_names": feature_names, "extra_features": HIST_SUMMARY_COLUMNS if args.model == "mlp_hist" else [],
              "history_items": hn.history_item_names() if args.model == "gru" else [],
              "split_rows": {s: int(len(idx[s])) for s in SPLIT_ORDER}, "split_positives": {s: int(y_all[idx[s]].sum()) for s in SPLIT_ORDER},
              "split_episodes": {s: sorted(set(int(x) for e in set(data["episodes"][idx[s]]) for x in e.split("-"))) for s in SPLIT_ORDER},
              "split_rollouts": {s: int(len(set(data["rollout"][idx[s]]))) for s in SPLIT_ORDER}}
    config = json.loads(json.dumps(config))   # plain Python types only: the checkpoints embed the config and reload with weights_only
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(run_dir / "tensorboard"))

    def evaluate_split(split_idx: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        model.eval()
        with torch.no_grad():
            s = torch.from_numpy(split_idx).to(device)
            h = hist_all[s] if hist_all is not None else None
            n = lengths_all[s] if lengths_all is not None else None
            total, bce, yaw_loss, logit, yaw = losses(model, args, x_all[s], h, n, y_t[s], w_t[s], y_yaw_all[s], mask_all[s], pos_weight, args.yaw_weight)
            p = torch.sigmoid(logit).cpu().numpy()
            yaw_np = yaw.cpu().numpy()
        out = {"loss": float(total), "bce": float(bce), "yaw_loss": float(yaw_loss)}
        out.update({f"flag_{k}": v for k, v in flag_metrics(y_all[split_idx], p).items()})
        out.update({f"yaw_{k}": v for k, v in yaw_metrics(data["yaw_target"][split_idx], yaw_np, data["yaw_mask"][split_idx], data["yaw_gain_deg"]).items()})
        return out, p, yaw_np

    rows: list[dict] = []
    best_value, best_epoch, since_best = None, -1, 0
    csv_file, csv_writer = None, None
    train_idx = tr.copy()
    log(f"\n{'epoch':>5} {'lr':>8} {'train':>7} {'val':>7} | {'val P':>5} {'val R':>5} {'esc':>5} {'AP':>5} {'AUROC':>5} | {'yawMAE°':>8} | {'gnorm':>6} {'s':>5}")
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        np.random.shuffle(train_idx)
        grad_norms = []
        for b in range(0, len(train_idx), args.batch_size):
            batch = torch.from_numpy(train_idx[b:b + args.batch_size]).to(device)
            h = hist_all[batch] if hist_all is not None else None
            n = lengths_all[batch] if lengths_all is not None else None
            total, _, _, _, _ = losses(model, args, x_all[batch], h, n, y_t[batch], w_t[batch], y_yaw_all[batch], mask_all[batch], pos_weight, args.yaw_weight)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), args.clip)))
            optimizer.step()
            scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "grad_norm_mean": float(np.mean(grad_norms)), "grad_norm_max": float(np.max(grad_norms))}
        for split in ("train", "val"):
            m, _, _ = evaluate_split(idx[split])
            row.update({f"{split}_{k}": v for k, v in m.items()})
        row.update(gpu_stats(device))
        row["epoch_seconds"] = time.perf_counter() - t0
        value = row["val_flag_ap"] if select_metric == "val_ap" else -row["val_loss"]
        improved = best_value is None or (not math.isnan(value) and value > best_value)
        if improved:
            best_value, best_epoch, since_best = value, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, run_dir / "checkpoint_best.pt")
        else:
            since_best += 1
        row["selected"] = int(improved)
        rows.append(row)
        if csv_writer is None:
            csv_file = (run_dir / "telemetry.csv").open("w", newline="")
            csv_writer = csv.DictWriter(csv_file, fieldnames=list(row))
            csv_writer.writeheader()
        csv_writer.writerow(row)
        csv_file.flush()
        if writer is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    writer.add_scalar(k, v, epoch)
        log(f"{epoch:>5} {row['lr']:>8.2e} {row['train_loss']:>7.4f} {row['val_loss']:>7.4f} | {row['val_flag_precision']:>5.2f} {row['val_flag_recall']:>5.2f} "
            f"{row['val_flag_escalation']:>5.3f} {row['val_flag_ap']:>5.2f} {row['val_flag_auroc']:>5.2f} | {row['val_yaw_mae_deg']:>8.2f} | "
            f"{row['grad_norm_mean']:>6.2f} {row['epoch_seconds']:>5.1f}{' *' if improved else ''}")
        if since_best >= args.patience:
            log(f"early stop: no improvement of {select_metric} for {args.patience} epochs")
            break
    torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, run_dir / "checkpoint_last.pt")
    if csv_file is not None:
        csv_file.close()
    if writer is not None:
        writer.close()

    best = next(r for r in rows if r["epoch"] == best_epoch)
    plot_curves(rows, run_dir / "curves.png", f"{run_dir.name}: best epoch {best_epoch} by {select_metric}")

    # threshold and calibration on the validation split at the best checkpoint
    model.load_state_dict(torch.load(run_dir / "checkpoint_best.pt", map_location=device)["model"])
    _, p_val, _ = evaluate_split(idx["val"])
    y_val = y_all[idx["val"]]
    threshold, rule = choose_threshold(y_val, p_val, args.target_recall) if y_val.sum() > 0 else (0.5, "no validation positive: default 0.5")
    at_t = flag_metrics(y_val, p_val, threshold)
    cal = calibration(y_val, p_val)
    config.update({"threshold": threshold, "threshold_rule": rule, "best_epoch": best_epoch, "epochs_run": len(rows),
                   "val_at_threshold": {k: at_t[k] for k in ("precision", "recall", "f1", "escalation", "tp", "fp", "fn", "tn")},
                   "val_calibration": {"ece": cal["ece"], "brier": cal["brier"]}})
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    (run_dir / "calibration_val.json").write_text(json.dumps(cal, indent=1))
    summary = {"config": config, "best_epoch": best_epoch, "epochs_run": len(rows), "best": best, "rows": rows}
    (run_dir / "telemetry.json").write_text(json.dumps(summary, indent=1))
    log(f"\nbest epoch {best_epoch} ({select_metric}): val loss {best['val_loss']:.4f}, at 0.5 P {best['val_flag_precision']:.2f} R {best['val_flag_recall']:.2f} "
        f"AP {best['val_flag_ap']:.3f} AUROC {best['val_flag_auroc']:.3f}; yaw MAE {best['val_yaw_mae_deg']:.2f} deg/step on {best['val_yaw_n']} open-finger rows")
    log(f"threshold {threshold:.2f} ({rule}): val precision {at_t['precision']:.3f} recall {at_t['recall']:.3f} flagged {at_t['escalation']:.3f} "
        f"(tp {at_t['tp']} fp {at_t['fp']} fn {at_t['fn']} tn {at_t['tn']}); calibration ECE {cal['ece']:.3f} Brier {cal['brier']:.3f}")
    log(f"\nrun folder: {run_dir}")
    log_file.close()
    return run_dir


if __name__ == "__main__":
    main()
