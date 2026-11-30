"""Train the confidence network on a dataset built by 1.dataset/build_dataset.py.

Recipe (see the README for the reasons): standardized inputs, a fully connected trunk (128 then 64 ReLU
units, dropout 0.1), a flag head (one logit, binary cross entropy weighted by negatives / positives of the
training split) and a yaw head (tanh, Huber loss against the geometric yaw target on open-finger steps
only), AdamW at 1e-3 with weight decay 1e-4, a cosine schedule with a 5-epoch warm-up, batches of 64, up to
200 epochs, gradient clipping at 1.0, early stopping on the validation average precision (or on the
validation loss when the validation split holds fewer than two positives), fixed seed.

Telemetry per epoch, written to telemetry.csv, telemetry.json and curves.png in the run folder (and to
TensorBoard with --tensorboard): total and per-head losses on the training and validation splits, accuracy,
precision, recall, F1, AUROC, average precision, confusion matrix at 0.5 and escalation rate (share of steps
flagged) on both splits, yaw MAE and RMSE in action units and in degrees per step, learning rate, gradient
norm (mean and max over the epoch, before clipping), GPU memory allocated and reserved, GPU utilization,
epoch time. The run folder also holds config.json, scaler.json, checkpoint_best.pt, checkpoint_last.pt and
train.log.

Example:
    .venv/bin/python 2.training-round-1/train.py --dataset 1.dataset/dataset_v1.npz --name v1
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import confidence_net as cn  # noqa: E402

# Telemetry curves: categorical slots 1 to 3 of the reference palette of the dataviz method (light mode).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


# ---------------------------------------------------------------------------------------------
# Data and metrics
# ---------------------------------------------------------------------------------------------
def load_dataset(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    cols = list(d["label_columns"])
    out = {"X": d["X"].astype(np.float32), "feature_names": list(d["feature_names"]), "episode": d["episode"], "step": d["step"],
           "split": d["split"], "phase": d["phase"], "fingers": d["fingers"], "router_action": d["router_action"],
           "router_p": d["router_p"], "expert_dyaw": d["expert_dyaw"], "yaw_gain_deg": float(d["yaw_gain_deg"])}
    for i, c in enumerate(cols):
        out[c] = d["Y"][:, i]
    n = len(out["X"])
    out["source"] = d["source"] if "source" in d.files else np.array(["replay"] * n)
    out["perturbation"] = d["perturbation"] if "perturbation" in d.files else np.array([""] * n)
    assert out["feature_names"] == cn.FEATURE_NAMES, "feature list of the dataset differs from confidence_net.py"
    return out


def flag_metrics(y: np.ndarray, p: np.ndarray, threshold: float = cn.FLAG_THRESHOLD) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = y.astype(int)
    pred = (p >= threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (tp + fp) and (tp + fn) and (precision + recall) else float("nan")
    two_classes = 0 < y.sum() < len(y)
    return {"n": int(len(y)), "n_pos": int(y.sum()), "accuracy": float((pred == y).mean()), "precision": precision, "recall": recall,
            "f1": f1, "auroc": float(roc_auc_score(y, p)) if two_classes else float("nan"),
            "ap": float(average_precision_score(y, p)) if y.sum() else float("nan"),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "escalation": float(pred.mean())}


def yaw_metrics(target: np.ndarray, pred: np.ndarray, mask: np.ndarray, gain_deg: float) -> dict:
    m = mask.astype(bool)
    if not m.any():
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "mae_deg": float("nan"), "rmse_deg": float("nan")}
    err = pred[m] - target[m]
    mae, rmse = float(np.abs(err).mean()), float(np.sqrt((err ** 2).mean()))
    return {"n": int(m.sum()), "mae": mae, "rmse": rmse, "mae_deg": mae * gain_deg, "rmse_deg": rmse * gain_deg}


def gpu_stats(device: torch.device) -> dict:
    out = {"gpu_mem_alloc_mb": 0.0, "gpu_mem_reserved_mb": 0.0, "gpu_util_pct": float("nan")}
    if device.type != "cuda":
        return out
    out["gpu_mem_alloc_mb"] = torch.cuda.memory_allocated(device) / 2**20
    out["gpu_mem_reserved_mb"] = torch.cuda.memory_reserved(device) / 2**20
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        out["gpu_util_pct"] = float(q.stdout.strip().splitlines()[0])
    except Exception:   # noqa: BLE001 - the utilization is optional telemetry
        pass
    return out


def losses(model: nn.Module, x: torch.Tensor, y_flag: torch.Tensor, y_yaw: torch.Tensor, mask: torch.Tensor,
           pos_weight: torch.Tensor, yaw_weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(total, bce, yaw loss, flag logits, yaw predictions) on one batch; the yaw loss is a mean over masked rows."""
    logit, yaw = model(x)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, y_flag, pos_weight=pos_weight)
    if mask.any():
        yaw_loss = nn.functional.smooth_l1_loss(yaw[mask], y_yaw[mask])
    else:
        yaw_loss = torch.zeros((), device=x.device)
    return bce + yaw_weight * yaw_loss, bce, yaw_loss, logit, yaw


def evaluate_split(model: nn.Module, data: dict, idx: np.ndarray, x_all: torch.Tensor, device: torch.device,
                   pos_weight: torch.Tensor, yaw_weight: float) -> dict:
    model.eval()
    with torch.no_grad():
        x = x_all[idx]
        y_flag = torch.from_numpy(data["flag"][idx]).to(device)
        y_yaw = torch.from_numpy(data["yaw_target"][idx]).to(device)
        mask = torch.from_numpy(data["yaw_mask"][idx].astype(bool)).to(device)
        total, bce, yaw_loss, logit, yaw = losses(model, x, y_flag, y_yaw, mask, pos_weight, yaw_weight)
        p = torch.sigmoid(logit).cpu().numpy()
        yaw_np = yaw.cpu().numpy()
    out = {"loss": float(total), "bce": float(bce), "yaw_loss": float(yaw_loss)}
    out.update({f"flag_{k}": v for k, v in flag_metrics(data["flag"][idx], p).items()})
    out.update({f"yaw_{k}": v for k, v in yaw_metrics(data["yaw_target"][idx], yaw_np, data["yaw_mask"][idx], data["yaw_gain_deg"]).items()})
    return out


# ---------------------------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------------------------
def plot_curves(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = [r["epoch"] for r in rows]
    panels = [
        ("Total loss", [("train", "train_loss"), ("val", "val_loss")]),
        ("Flag loss (weighted BCE)", [("train", "train_bce"), ("val", "val_bce")]),
        ("Yaw loss (Huber, open fingers)", [("train", "train_yaw_loss"), ("val", "val_yaw_loss")]),
        ("Validation flag at 0.5", [("precision", "val_flag_precision"), ("recall", "val_flag_recall"), ("escalation", "val_flag_escalation")]),
        ("Validation ranking", [("AUROC", "val_flag_auroc"), ("average precision", "val_flag_ap")]),
        ("Yaw MAE, degrees per step", [("train", "train_yaw_mae_deg"), ("val", "val_yaw_mae_deg")]),
        ("Learning rate", [("lr", "lr")]),
        ("Gradient norm before clipping", [("mean", "grad_norm_mean"), ("max", "grad_norm_max")]),
        ("GPU memory, MB", [("allocated", "gpu_mem_alloc_mb"), ("reserved", "gpu_mem_reserved_mb")]),
        ("GPU utilization, %", [("utilization", "gpu_util_pct")]),
        ("Epoch time, s", [("epoch", "epoch_seconds")]),
        ("Train flag at 0.5", [("precision", "train_flag_precision"), ("recall", "train_flag_recall"), ("escalation", "train_flag_escalation")]),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), facecolor=SURFACE)
    for ax, (name, series) in zip(axes.flat, panels):
        ax.set_facecolor(SURFACE)
        for color, (label, key) in zip(SERIES, series):
            ax.plot(e, [r.get(key, float("nan")) for r in rows], color=color, linewidth=2, label=label)
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
        if name.startswith("Learning"):
            ax.set_yscale("log")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", color=INK_2, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", default="v1")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30, help="epochs without improvement of the selection metric before stopping")
    parser.add_argument("--select-metric", default="val_ap", choices=["val_ap", "val_loss"])
    parser.add_argument("--yaw-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=None, help="weight of the positive class in the BCE (default: negatives / positives of the training split)")
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"{stamp}_{args.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "train.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    data = load_dataset(args.dataset)
    idx = {s: np.where(data["split"] == s)[0] for s in ("train", "val", "test")}
    n_pos, n_neg = int(data["flag"][idx["train"]].sum()), int(len(idx["train"]) - data["flag"][idx["train"]].sum())
    pos_weight_value = args.pos_weight if args.pos_weight is not None else (n_neg / n_pos if n_pos else 1.0)
    val_pos = int(data["flag"][idx["val"]].sum())
    select_metric = args.select_metric
    if select_metric == "val_ap" and val_pos < 2:
        select_metric = "val_loss"
        log(f"WARNING: the validation split holds {val_pos} positive(s); the selection metric falls back to val_loss")

    log(f"Confidence network training, run {run_dir.name}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"dataset {args.dataset.name}: {len(data['X'])} rows, {data['X'].shape[1]} features; "
        f"train {len(idx['train'])} (positives {n_pos}), val {len(idx['val'])} (positives {val_pos}), test {len(idx['test'])} (not used here)")
    log(f"pos_weight {pos_weight_value:.2f}, yaw weight {args.yaw_weight}, selection metric {select_metric}, device {device}")

    scaler = cn.Scaler.fit(data["X"][idx["train"]])
    scaler.save(run_dir / "scaler.json")
    x_all = torch.from_numpy(scaler.transform(data["X"])).to(device)
    y_flag_all = torch.from_numpy(data["flag"]).to(device)
    y_yaw_all = torch.from_numpy(data["yaw_target"]).to(device)
    mask_all = torch.from_numpy(data["yaw_mask"].astype(bool)).to(device)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)

    model = cn.ConfidenceNet(data["X"].shape[1], tuple(args.hidden), args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: {model}\nparameters: {n_params}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(idx["train"]) / args.batch_size)
    total_steps, warmup_steps = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    config = {"name": args.name, "dataset": str(args.dataset), "hidden": args.hidden, "dropout": args.dropout, "lr": args.lr,
              "weight_decay": args.weight_decay, "batch_size": args.batch_size, "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
              "patience": args.patience, "select_metric": select_metric, "yaw_weight": args.yaw_weight, "pos_weight": pos_weight_value,
              "clip": args.clip, "seed": args.seed, "device": str(device), "n_features": int(data["X"].shape[1]), "n_params": n_params,
              "threshold": cn.FLAG_THRESHOLD, "yaw_gain_deg": data["yaw_gain_deg"], "feature_names": cn.FEATURE_NAMES,
              "train_episodes": sorted(int(e) for e in set(data["episode"][idx["train"]])),
              "val_episodes": sorted(int(e) for e in set(data["episode"][idx["val"]])),
              "test_episodes": sorted(int(e) for e in set(data["episode"][idx["test"]]))}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(run_dir / "tensorboard"))

    rows: list[dict] = []
    best_value, best_epoch, since_best = None, -1, 0
    csv_file, csv_writer = None, None
    train_idx = idx["train"].copy()
    log(f"\n{'epoch':>5} {'lr':>8} {'train':>7} {'val':>7} | {'val P':>5} {'val R':>5} {'esc':>5} {'AP':>5} {'AUROC':>5} | {'yawMAE°':>8} | {'gnorm':>6} {'s':>5}")
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        np.random.shuffle(train_idx)
        grad_norms = []
        for b in range(0, len(train_idx), args.batch_size):
            batch = torch.from_numpy(train_idx[b:b + args.batch_size]).to(device)
            total, _, _, _, _ = losses(model, x_all[batch], y_flag_all[batch], y_yaw_all[batch], mask_all[batch], pos_weight, args.yaw_weight)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), args.clip)))
            optimizer.step()
            scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "grad_norm_mean": float(np.mean(grad_norms)), "grad_norm_max": float(np.max(grad_norms))}
        for split in ("train", "val"):
            row.update({f"{split}_{k}": v for k, v in evaluate_split(model, data, idx[split], x_all, device, pos_weight, args.yaw_weight).items()})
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
    summary = {"config": config, "best_epoch": best_epoch, "epochs_run": len(rows), "best": best, "rows": rows}
    (run_dir / "telemetry.json").write_text(json.dumps(summary, indent=1))
    plot_curves(rows, run_dir / "curves.png", f"{run_dir.name}: best epoch {best_epoch} by {select_metric}")

    # validation per phase at the best checkpoint
    model.load_state_dict(torch.load(run_dir / "checkpoint_best.pt", map_location=device)["model"])
    model.eval()
    with torch.no_grad():
        logit, yaw = model(x_all[idx["val"]])
    p = torch.sigmoid(logit).cpu().numpy()
    yaw_np = yaw.cpu().numpy()
    log(f"\nbest epoch {best_epoch} ({select_metric}): val loss {best['val_loss']:.4f}, flag P {best['val_flag_precision']:.2f} R {best['val_flag_recall']:.2f} "
        f"F1 {best['val_flag_f1']:.2f} AP {best['val_flag_ap']:.2f} AUROC {best['val_flag_auroc']:.2f} escalation {best['val_flag_escalation']:.3f} "
        f"(tp {best['val_flag_tp']} fp {best['val_flag_fp']} fn {best['val_flag_fn']} tn {best['val_flag_tn']}); "
        f"yaw MAE {best['val_yaw_mae']:.3f} ({best['val_yaw_mae_deg']:.2f} deg/step) on {best['val_yaw_n']} open-finger steps")
    log(f"\nvalidation per rule phase at the best checkpoint ({'phase':<32} n, positives, flagged, recall, yaw MAE deg on open fingers):")
    phases = data["phase"][idx["val"]]
    for ph in cn.ACTIONS:
        sel = phases == ph
        if not sel.any():
            continue
        y = data["flag"][idx["val"]][sel]
        flagged = p[sel] >= cn.FLAG_THRESHOLD
        rec = (flagged & (y == 1)).sum() / y.sum() if y.sum() else float("nan")
        ym = yaw_metrics(data["yaw_target"][idx["val"]][sel], yaw_np[sel], data["yaw_mask"][idx["val"]][sel], data["yaw_gain_deg"])
        log(f"  {ph:<32} {sel.sum():>4} {int(y.sum()):>3} {int(flagged.sum()):>4} {rec:>6.2f} {ym['mae_deg']:>8.2f}")
    log(f"\nrun folder: {run_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
