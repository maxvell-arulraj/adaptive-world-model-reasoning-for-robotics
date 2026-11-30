#!/usr/bin/env python3
"""Round 9 trainer for the ablation study: the round 3 / round 4 recipe of ``4.training-round-3/train_r3.py`` (same
data helpers, scalers, weighted BCE on the intervention logit plus the Huber yaw loss, AdamW, cosine schedule with
warm-up, gradient clipping, threshold chosen on validation), with these additions:

* **models** (``models_v9``): ``mlp``, ``mlp_hist``, ``gru``, ``lstm``; for the recurrent ones the hidden size, the
  layers, the history length, the pooling of the memory (``last`` or ``last_mean``) and ``--summaries`` (the four
  hand-made history summaries of ``mlp_hist`` appended to the current features, next to the learned memory);
* **type weights** (``--type-weights``, option B of the round 9 balancing): every positive row weighted so that cube
  pushed, grip slipped and slow carry the same total weight in the training rows (``other`` kept at 1); the weight
  multiplies the rollout weight. The failure type of a row: ``slow`` when the window is prolonged, else its stored
  ``error_type`` (``cube_pushed``, ``hold_lost_slip`` = grip slipped, anything else = other);
* **no early stop by default** (``--patience 0``): every run trains its full ``--epochs``, so that every curve is
  complete;
* **checkpoints**: every ``--ckpt-every`` epochs (``checkpoints/epoch_XXXX.pt``), plus ``checkpoint_best_ap.pt``
  (best validation AP), ``checkpoint_best_loss.pt`` (lowest validation BCE) and ``checkpoint_last.pt``;
* **records per epoch** (``telemetry.csv`` / ``telemetry.json``), for train and validation: loss, weighted BCE, plain
  BCE (no weights: the log loss), yaw loss and yaw MAE, AP, AUROC, precision, recall and flagged share at 0.5, ECE and
  Brier score, and per failure type the AP (the rows of that type against every negative) and the recall at 0.5, plus
  their mean over the three main types (``ap_macro``);
* **validation scores of every epoch** (``val_scores.npy``, epochs x validation rows; float16 in the runs of stages A
  to F, which rounds scores close to 1 and lowers the AP recomputed from them for overconfident networks; float32
  since) with
  ``val_rows.npz`` (label, failure type, rollout of every validation row): precision-recall curves and selection rules
  can be redrawn later for any epoch without running the network again;
* **selection rules** (``summary.json``): ``best_ap``, ``best_loss``, ``last`` and ``smooth10`` (the best mean
  validation AP over the 10 epochs ending at a saved checkpoint), with the validation metrics at the chosen epoch.

Only the train and validation splits are read. Run folders go to ``train_runs/<stamp>_<name>_seed<seed>``.

    .venv/bin/python 10.training-round-9/train_v9.py --dataset 10.training-round-9/dataset_v9_grasp.npz --name gru8 --model gru --history-len 8 --type-weights --seed 0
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
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
sys.path.insert(0, str(HERE))
import train_r3 as t3  # noqa: E402
import models_v9 as mv9  # noqa: E402

cn, hn = t3.cn, t3.hn
TYPES = ("cube_pushed", "grip_slipped", "slow", "other")
MAIN = TYPES[:3]
SPLITS = ("train", "val")


def row_types(path: Path, data: dict, y: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Failure type of every usable positive row ('' elsewhere)."""
    et = np.load(path, allow_pickle=False)["error_type"].astype(str)
    prol = data["prolonged"] == 1
    pos = usable & (y == 1)
    t = np.full(len(y), "", dtype="<U12")
    t[pos & prol] = "slow"
    t[pos & ~prol & (et == "cube_pushed")] = "cube_pushed"
    t[pos & ~prol & (et == "hold_lost_slip")] = "grip_slipped"
    t[pos & ~prol & (et != "cube_pushed") & (et != "hold_lost_slip")] = "other"
    return t


def build_model(args, n_features: int, n_item: int) -> nn.Module:
    if args.model in ("gru", "lstm"):
        return mv9.RecurrentNet(n_features, n_item, args.model, args.gru_hidden, args.gru_layers, args.pooling, tuple(args.hidden), args.dropout,
                                tuple(args.hidden))
    return cn.ConfidenceNet(n_features, tuple(args.hidden), args.dropout)


def metrics(y: np.ndarray, p: np.ndarray, types: np.ndarray) -> dict:
    m = t3.flag_metrics(y, p)
    cal = t3.calibration(y, p)
    out = {"ap": m["ap"], "auroc": m["auroc"], "precision": m["precision"], "recall": m["recall"], "escalation": m["escalation"],
           "ece": cal["ece"], "brier": cal["brier"]}
    neg = y == 0
    for t in TYPES:
        sel = types == t
        if sel.any():
            mt = t3.flag_metrics(y[sel | neg], p[sel | neg])
            out[f"ap_{t}"], out[f"recall_{t}"] = mt["ap"], float((p[sel] >= 0.5).mean())
        else:
            out[f"ap_{t}"], out[f"recall_{t}"] = float("nan"), float("nan")
    vals = [out[f"ap_{t}"] for t in MAIN if not math.isnan(out[f"ap_{t}"])]
    out["ap_macro"] = float(np.mean(vals)) if vals else float("nan")
    return out


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--stage", default="", help="ablation stage tag stored in the config (A, B1, ...)")
    parser.add_argument("--out-dir", type=Path, default=HERE / "train_runs")
    parser.add_argument("--model", default="mlp", choices=["mlp", "mlp_hist", "gru", "lstm"])
    parser.add_argument("--target", default="outcome", choices=["outcome", "rule_flag"])
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--gru-hidden", type=int, default=32)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--pooling", default="last", choices=["last", "last_mean"])
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--summaries", action="store_true", help="gru / lstm: append the four hand-made history summaries to the current features")
    parser.add_argument("--type-weights", action="store_true", help="option B: equal total weight of cube pushed, grip slipped and slow")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=0, help="early stop after this many epochs without a better validation AP; 0 = never")
    parser.add_argument("--ckpt-every", type=int, default=10)
    parser.add_argument("--yaw-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--rollout-cap", type=int, default=60, help="rows of one rollout beyond which its rows are down-weighted; 0 = no rollout weight")
    parser.add_argument("--target-recall", type=float, default=0.9)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"{stamp}_{args.name}_seed{args.seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "train.log").open("w")

    def log(line: str = "") -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    data = t3.load_dataset_v3(args.dataset)
    y_full, usable = t3.target_arrays(data, args.target)
    types_full = row_types(args.dataset, data, y_full, usable)
    gidx = {s: np.where((data["split"] == s) & usable)[0] for s in SPLITS}
    rows_used = np.concatenate([gidx[s] for s in SPLITS])
    loc = {s: np.arange(len(gidx["train"])) if s == "train" else len(gidx["train"]) + np.arange(len(gidx["val"])) for s in SPLITS}
    y_all, types_all = y_full[rows_used], types_full[rows_used]
    weights = t3.rollout_weights(data, args.rollout_cap)[rows_used] if args.rollout_cap > 0 else np.ones(len(rows_used), np.float32)
    tr = loc["train"]
    type_weight = {t: 1.0 for t in TYPES}
    counts = {t: int((types_all[tr] == t).sum()) for t in TYPES}
    if args.type_weights:
        present = [t for t in MAIN if counts[t]]
        mean = sum(counts[t] for t in present) / len(present)
        type_weight.update({t: mean / counts[t] for t in present})
    tw = np.asarray([type_weight.get(t, 1.0) if t else 1.0 for t in types_all], dtype=np.float32)
    weights = (weights * tw).astype(np.float32)
    w_pos, w_neg = float(weights[tr][y_all[tr] == 1].sum()), float(weights[tr][y_all[tr] == 0].sum())
    pos_weight_value = args.pos_weight if args.pos_weight is not None else (w_neg / w_pos if w_pos > 0 else 1.0)
    log(f"Round 9 training ({args.model}, stage {args.stage or '-'}), run {run_dir.name}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"dataset {args.dataset.name} (sha256 {data['sha256'][:16]}): " + ", ".join(
        f"{s} {len(gidx[s])} rows (positives {int(y_all[loc[s]].sum())}: " + ", ".join(f"{t} {int((types_all[loc[s]] == t).sum())}" for t in TYPES) + ")"
        for s in SPLITS))
    log(f"type weights {type_weight if args.type_weights else 'off'}; pos_weight {pos_weight_value:.2f} (weighted train negatives {w_neg:.1f} / "
        f"positives {w_pos:.1f}); rollout cap {args.rollout_cap or 'off'}; device {device}")

    X = data["X"]
    feature_names = list(data["feature_names"])
    if args.model == "mlp_hist" or args.summaries:
        X = np.concatenate([X, t3.hist_summary_features(data)], axis=1)
        feature_names += t3.HIST_SUMMARY_COLUMNS
    X = X[rows_used]
    mean_x, std_x = X[tr].mean(axis=0), X[tr].std(axis=0)
    binary = np.all((X[tr] == 0) | (X[tr] == 1), axis=0)
    mean_x[binary], std_x[binary] = 0.0, 1.0
    std_x[std_x < 1e-6] = 1.0
    (run_dir / "scaler.json").write_text(json.dumps({"schema": "v3", "feature_names": feature_names, "mean": mean_x.tolist(), "std": std_x.tolist()}))
    x_all = torch.from_numpy(((X - mean_x) / std_x).astype(np.float32)).to(device)
    hist_all = lengths_all = None
    n_item = 0
    if args.model in ("gru", "lstm"):
        items = t3.history_items(data)
        train_rollouts = np.unique(data["seq_index"][gidx["train"]])
        train_items = np.concatenate([items[int(data["seq_offset"][s]): int(data["seq_offset"][s]) + int(data["seq_len"][s])] for s in train_rollouts])
        hscaler = hn.HistoryScaler.fit(train_items, hn.history_item_names())
        hscaler.save(run_dir / "history_scaler.json")
        win, lengths = t3.windows(data, items, rows_used, args.history_len)
        hist_all = torch.from_numpy(hscaler.transform(win, lengths)).to(device)
        lengths_all = torch.from_numpy(lengths).to(device)
        n_item = items.shape[1]
        log(f"history: {args.history_len} items of {n_item} values; mean window length on train {float(lengths[tr].mean()):.1f}")
    y_t = torch.from_numpy(y_all).to(device)
    w_t = torch.from_numpy(weights).to(device)
    y_yaw = torch.from_numpy(data["yaw_target"][rows_used].astype(np.float32)).to(device)
    mask_yaw = torch.from_numpy(data["yaw_mask"][rows_used].astype(bool)).to(device)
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

    def forward(sel: torch.Tensor):
        if hist_all is not None:
            return model(x_all[sel], hist_all[sel], lengths_all[sel])
        return model(x_all[sel])

    def loss_terms(sel: torch.Tensor):
        logit, yaw = forward(sel)
        y, w, m = y_t[sel], w_t[sel], mask_yaw[sel]
        bce = nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight, reduction="none")
        bce = (bce * w).sum() / w.sum()
        yaw_loss = nn.functional.smooth_l1_loss(yaw[m], y_yaw[sel][m]) if m.any() else torch.zeros((), device=device)
        return bce + args.yaw_weight * yaw_loss, bce, yaw_loss, logit, yaw

    def evaluate(split: str) -> tuple[dict, np.ndarray]:
        model.eval()
        with torch.no_grad():
            sel = torch.from_numpy(loc[split]).to(device)
            total, bce, yaw_loss, logit, yaw = loss_terms(sel)
            plain = nn.functional.binary_cross_entropy_with_logits(logit, y_t[sel])
            p = torch.sigmoid(logit).cpu().numpy()
            yaw_np = yaw.cpu().numpy()
        s = loc[split]
        out = {"loss": float(total), "bce": float(bce), "bce_plain": float(plain), "yaw_loss": float(yaw_loss)}
        out.update(metrics(y_all[s], p, types_all[s]))
        out["yaw_mae_deg"] = t3.yaw_metrics(data["yaw_target"][rows_used][s], yaw_np, data["yaw_mask"][rows_used][s], data["yaw_gain_deg"])["mae_deg"]
        return out, p

    config = {"name": args.name, "stage": args.stage, "round": 9, **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "dataset_sha256": data["sha256"], "n_features": int(X.shape[1]), "n_item": int(n_item), "n_params": int(n_params),
              "type_weight": type_weight, "train_type_counts": counts, "pos_weight_value": pos_weight_value,
              "split_rows": {s: int(len(loc[s])) for s in SPLITS}, "split_positives": {s: int(y_all[loc[s]].sum()) for s in SPLITS},
              "feature_names": feature_names, "history_items": hn.history_item_names() if n_item else []}
    config = json.loads(json.dumps(config))
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    vs = loc["val"]
    np.savez(run_dir / "val_rows.npz", y=y_all[vs], type=types_all[vs], rollout=data["rollout"][rows_used][vs].astype(str), row=rows_used[vs])

    rows, val_scores = [], []
    best = {"best_ap": (-1.0, 0), "best_loss": (float("inf"), 0)}
    since_best = 0
    csv_file = csv_writer = None
    train_idx = tr.copy()
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        np.random.shuffle(train_idx)
        grad_norms = []
        for b in range(0, len(train_idx), args.batch_size):
            batch = torch.from_numpy(train_idx[b:b + args.batch_size]).to(device)
            total, _, _, _, _ = loss_terms(batch)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), args.clip)))
            optimizer.step()
            scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "grad_norm_mean": float(np.mean(grad_norms)), "grad_norm_max": float(np.max(grad_norms))}
        for split in SPLITS:
            m, p = evaluate(split)
            row.update({f"{split}_{k}": v for k, v in m.items()})
            if split == "val":
                val_scores.append(p.astype(np.float32))
        row["epoch_seconds"] = time.perf_counter() - t0
        state = {"model": model.state_dict(), "epoch": epoch, "config": config}
        if not math.isnan(row["val_ap"]) and row["val_ap"] > best["best_ap"][0]:
            best["best_ap"] = (row["val_ap"], epoch)
            torch.save(state, run_dir / "checkpoint_best_ap.pt")
            since_best = 0
        else:
            since_best += 1
        if row["val_bce"] < best["best_loss"][0]:
            best["best_loss"] = (row["val_bce"], epoch)
            torch.save(state, run_dir / "checkpoint_best_loss.pt")
        if epoch % args.ckpt_every == 0:
            torch.save(state, run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt")
        rows.append(row)
        if csv_writer is None:
            csv_file = (run_dir / "telemetry.csv").open("w", newline="")
            csv_writer = csv.DictWriter(csv_file, fieldnames=list(row))
            csv_writer.writeheader()
        csv_writer.writerow(row)
        csv_file.flush()
        if epoch == 1 or epoch % 25 == 0:
            log(f"epoch {epoch:4d} lr {row['lr']:.2e} train loss {row['train_loss']:.4f} val loss {row['val_loss']:.4f} bce {row['val_bce']:.4f} | "
                f"val AP {row['val_ap']:.3f} macro {row['val_ap_macro']:.3f} (pushed {row['val_ap_cube_pushed']:.2f} slipped {row['val_ap_grip_slipped']:.2f} "
                f"slow {row['val_ap_slow']:.2f}) AUROC {row['val_auroc']:.3f} | {row['epoch_seconds']:.2f} s")
        if args.patience and since_best >= args.patience:
            log(f"early stop at epoch {epoch}: no better validation AP for {args.patience} epochs")
            break
    torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, run_dir / "checkpoint_last.pt")
    csv_file.close()
    np.save(run_dir / "val_scores.npy", np.stack(val_scores))

    ap = np.asarray([r["val_ap"] for r in rows])
    ends = [e for e in range(args.ckpt_every, len(rows) + 1, args.ckpt_every) if e >= 10]
    smooth = max(ends, key=lambda e: float(np.nanmean(ap[e - 10:e]))) if ends else len(rows)
    rules = {"best_ap": best["best_ap"][1], "best_loss": best["best_loss"][1], "last": len(rows), "smooth10": smooth}
    keys = ("val_ap", "val_ap_macro", "val_ap_cube_pushed", "val_ap_grip_slipped", "val_ap_slow", "val_auroc", "val_bce", "val_bce_plain",
            "val_ece", "val_brier", "val_recall_cube_pushed", "val_recall_grip_slipped", "val_recall_slow", "train_ap", "train_bce")
    selection = {r: {"epoch": e, **{k: rows[e - 1][k] for k in keys}} for r, e in rules.items()}
    if smooth:
        selection["smooth10"]["val_ap_mean10"] = float(np.nanmean(ap[smooth - 10:smooth]))

    # threshold and calibration on validation at the best-AP checkpoint (as in rounds 3 to 7)
    model.load_state_dict(torch.load(run_dir / "checkpoint_best_ap.pt", map_location=device)["model"])
    _, p_val = evaluate("val")
    y_val = y_all[vs]
    threshold, rule = t3.choose_threshold(y_val, p_val, args.target_recall)
    at_t = t3.flag_metrics(y_val, p_val, threshold)
    cal = t3.calibration(y_val, p_val)
    elapsed = time.perf_counter() - t_start
    summary = {"config": config, "epochs_run": len(rows), "seconds": elapsed, "selection": selection,
               "threshold": {"value": threshold, "rule": rule, "checkpoint": "best_ap",
                             **{k: at_t[k] for k in ("precision", "recall", "f1", "escalation", "tp", "fp", "fn", "tn")}},
               "calibration_best_ap": {"ece": cal["ece"], "brier": cal["brier"], "bins": cal["bins"]}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (run_dir / "telemetry.json").write_text(json.dumps({"config": config, "rows": rows}, indent=1))
    log(f"\nselection: " + "; ".join(f"{r} epoch {s['epoch']} AP {s['val_ap']:.3f} macro {s['val_ap_macro']:.3f}" for r, s in selection.items()))
    log(f"threshold {threshold:.2f} ({rule}) at best_ap: precision {at_t['precision']:.3f} recall {at_t['recall']:.3f}; ECE {cal['ece']:.3f}; "
        f"{elapsed:.0f} s")
    log(f"run folder: {run_dir}")
    log_file.close()
    return run_dir


if __name__ == "__main__":
    main()
