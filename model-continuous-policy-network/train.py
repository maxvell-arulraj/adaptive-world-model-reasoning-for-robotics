#!/usr/bin/env python3
"""Train one policy network on ``sets/train.npz`` (behaviour cloning of the expert labels), validate offline on
``sets/val.npz``.

Every row of a set is one visited state. For a row, the input is the current state (``mlp``) or the last ``--history``
states of the same rollout (``gru``, ``transformer``; padded with the first state of the rollout), and the target is the
expert label of the next ``--chunk`` rows of the same rollout (positions past the end of the rollout are masked). In a
noisy rollout these are the expert labels of the states the noisy actions led to, not a clean continuation.

Loss: mean squared error on the four moves, plus (``--gripper-loss bce``) the binary cross-entropy of the gripper
command (the expert's gripper command is always -1 or +1), or (``mse``) the squared error on it as on the moves.

Rows used: ``--origins`` (0 clean expert, 1 noisy expert, 3 round 9 run), ``--scene-frac`` of the training scenes,
plus any ``--extra`` set in the same format (DAgger data). ``--chunk-future-origins 0`` trains the chunk positions
after the first on the clean expert rollouts only (the first position on every row). The checkpoint with the lowest validation loss is kept
(``model_best.pt``) next to the last one (``model_last.pt``).

Output folder ``train_runs/<stage>_<name>_seed<seed>/``: ``config.json`` (options, input statistics), ``history.csv``
(one line per epoch), ``summary.json`` (offline validation metrics of the kept checkpoint), the two checkpoints.

    <test 9 venv>/bin/python train.py --name mlp --stage A --model mlp --features rel
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import policy_lib as pl

HERE = Path(__file__).resolve().parent
ORIGIN_NAMES = {0: "clean", 1: "noisy", 2: "setup", 3: "round9", 4: "dagger"}


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", choices=list(pl.MODELS), default="mlp")
    p.add_argument("--features", choices=pl.FEATURE_SETS, default="rel")
    p.add_argument("--gripper-loss", choices=["bce", "mse"], default="bce")
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--history", type=int, default=1)
    p.add_argument("--hidden", type=int, nargs="*", default=[256, 256])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--gru-layers", type=int, default=1)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dec-layers", type=int, default=1)
    p.add_argument("--execution", default="ens:0.0", help="default execution of a chunk in closed loop (see policy_lib)")
    p.add_argument("--origins", type=int, nargs="*", default=[0, 1, 3])
    p.add_argument("--scene-frac", type=float, default=1.0)
    p.add_argument("--chunk-future-origins", type=int, nargs="*", default=None,
                   help="chunk positions after the first are trained only on rows of these origins (default: all)")
    p.add_argument("--extra", nargs="*", default=[], help="extra training sets (npz, same format), e.g. DAgger data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grip-weight", type=float, default=1.0)
    p.add_argument("--out", default="train_runs")
    return p.parse_args()


def load_set(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in ("raw", "expert", "origin", "run", "step")}


def concat(parts: list[dict]) -> dict:
    out, offset = {}, 0
    runs = []
    for p in parts:
        runs.append(p["run"] + offset)
        offset += int(p["run"].max()) + 1 if len(p["run"]) else 0
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("raw", "expert", "origin")}
    out["run"] = np.concatenate(runs)
    return out


def indices(run: np.ndarray, H: int, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """History rows (N, H), oldest first, clamped to the first row of the rollout; chunk rows (N, K) and their mask.
    Rows of one rollout are contiguous and in step order in every set."""
    n = len(run)
    i = np.arange(n)
    change = np.r_[True, run[1:] != run[:-1]]
    first = np.maximum.accumulate(np.where(change, i, 0))
    end_change = np.r_[run[1:] != run[:-1], True]
    last = np.minimum.accumulate(np.where(end_change, i, n - 1)[::-1])[::-1]
    hist = np.maximum(i[:, None] - np.arange(H - 1, -1, -1)[None], first[:, None])
    fut = i[:, None] + np.arange(K)[None]
    mask = fut <= last[:, None]
    return hist, np.minimum(fut, last[:, None]), mask


class Batches:
    def __init__(self, data: dict, cfg: dict, mean: np.ndarray, std: np.ndarray, device: str):
        H = cfg["history"] if cfg["model"] != "mlp" else 1
        feats = (pl.features(data["raw"], cfg["features"]) - mean) / std
        hist, fut, mask = indices(data["run"], H, cfg["chunk"])
        if cfg.get("chunk_future_origins") is not None:      # the future of a disturbed rollout is not a clean continuation
            mask[:, 1:] &= np.isin(data["origin"], cfg["chunk_future_origins"])[:, None]
        self.X = torch.tensor(feats, device=device)
        self.Y = torch.tensor(data["expert"], dtype=torch.float32, device=device)
        self.hist = torch.tensor(hist, device=device)
        self.fut = torch.tensor(fut, device=device)
        self.mask = torch.tensor(mask, device=device)
        self.origin = data["origin"]
        self.n = len(feats)

    def get(self, idx: torch.Tensor):
        return self.X[self.hist[idx]], self.Y[self.fut[idx]], self.mask[idx]


def loss_terms(out: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, gripper_loss: str):
    m = mask.float()
    move = ((out[..., :4] - y[..., :4]) ** 2).mean(-1)
    if gripper_loss == "bce":
        grip = F.binary_cross_entropy_with_logits(out[..., 4], (y[..., 4] > 0).float(), reduction="none")
    else:
        grip = (out[..., 4] - y[..., 4]) ** 2
    denom = m.sum().clamp(min=1)
    return (move * m).sum() / denom, (grip * m).sum() / denom


@torch.no_grad()
def evaluate(model, b: Batches, cfg: dict, bs: int = 8192) -> dict:
    model.eval()
    outs = []
    for s in range(0, b.n, bs):
        idx = torch.arange(s, min(s + bs, b.n), device=b.X.device)
        x, _, _ = b.get(idx)
        outs.append(model(x))
    out = torch.cat(outs)
    y, mask = b.Y[b.fut], b.mask
    mv, gr = loss_terms(out, y, mask, cfg["gripper_loss"])
    o0, y0 = out[:, 0].cpu().numpy(), b.Y.cpu().numpy()
    act = pl.to_action(o0, cfg["gripper_loss"])
    se = ((np.clip(o0[:, :4], -1, 1) - y0[:, :4]) ** 2)
    grip_ok = (act[:, 4] > 0) == (y0[:, 4] > 0)
    res = {"loss": float(mv + cfg["grip_weight"] * gr), "move_mse_chunk": float(mv), "grip_loss_chunk": float(gr),
           "move_mse": float(se.mean()), "grip_acc": float(grip_ok.mean()),
           **{f"mse_{f}": float(se[:, j].mean()) for j, f in enumerate(["dx", "dy", "dz", "dyaw"])}}
    for o, name in ORIGIN_NAMES.items():
        sel = b.origin == o
        if sel.any():
            res[f"move_mse_{name}"] = float(se[sel].mean())
            res[f"grip_acc_{name}"] = float(grip_ok[sel].mean())
    model.train()
    return res


def main() -> None:
    a = parse()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)            # the GPU trains; the CPU cores are left to the simulator workers
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {k.replace("-", "_"): v for k, v in vars(a).items()}
    if cfg["model"] == "mlp":
        cfg["history"] = 1

    train = load_set(HERE / "sets" / "train.npz")
    keep = np.isin(train["origin"], a.origins)
    if a.scene_frac < 1.0:
        runs = json.loads((HERE / "sets" / "train_runs.json").read_text())["runs"]
        scenes = sorted({tuple(r["episodes"]) for r in runs})
        chosen = {scenes[j] for j in rng.permutation(len(scenes))[: int(round(a.scene_frac * len(scenes)))]}
        run_ok = np.array([tuple(r["episodes"]) in chosen for r in runs])
        keep &= run_ok[train["run"]]
    parts = [{k: v[keep] for k, v in train.items()}]
    for e in a.extra:
        x = load_set(Path(e) if Path(e).is_absolute() else HERE / e)
        x["origin"] = np.full(len(x["raw"]), 4, dtype=np.int8)
        parts.append(x)
    data = concat(parts)
    val = load_set(HERE / "sets" / "val.npz")

    f_train = pl.features(data["raw"], a.features)
    mean, std = f_train.mean(0), f_train.std(0) + 1e-6
    cfg.update(feat_mean=mean.tolist(), feat_std=std.tolist(), n_train_rows=int(len(f_train)),
               train_rows_by_origin={ORIGIN_NAMES[int(o)]: int((data["origin"] == o).sum()) for o in np.unique(data["origin"])})
    tb = Batches(data, cfg, mean, std, device)
    vb = Batches(val, cfg, mean, std, device)

    model = pl.build_model(cfg, len(mean)).to(device)
    cfg["n_params"] = pl.n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = (tb.n + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.05)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = HERE / a.out / f"{a.stage}_{a.name}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg["started"] = stamp
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{out.name}: {cfg['n_params']} parameters, {tb.n} training rows {cfg['train_rows_by_origin']}, {vb.n} validation rows, "
          f"{steps_per_epoch} steps per epoch, device {device}", flush=True)

    hist_rows, best, t0 = [], None, time.time()
    g = torch.Generator(device=device)
    g.manual_seed(a.seed)
    for epoch in range(1, a.epochs + 1):
        perm = torch.randperm(tb.n, device=device, generator=g)
        tot_mv = tot_gr = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * a.batch:(s + 1) * a.batch]
            x, y, mask = tb.get(idx)
            mv, gr = loss_terms(model(x), y, mask, a.gripper_loss)
            loss = mv + a.grip_weight * gr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_mv += mv.detach()
            tot_gr += gr.detach()
        v = evaluate(model, vb, cfg)
        row = {"epoch": epoch, "train_move_mse_chunk": float(tot_mv) / steps_per_epoch, "train_grip_loss_chunk": float(tot_gr) / steps_per_epoch,
               **{f"val_{k}": val for k, val in v.items()}, "seconds": round(time.time() - t0, 1)}
        hist_rows.append(row)
        if best is None or v["loss"] < best[1]["loss"]:
            best = (epoch, v)
            torch.save(model.state_dict(), out / "model_best.pt")
        print(f"epoch {epoch:3d} train {row['train_move_mse_chunk']:.4f}/{row['train_grip_loss_chunk']:.4f} val loss {v['loss']:.4f} "
              f"move mse {v['move_mse']:.4f} grip acc {v['grip_acc']:.4f} ({row['seconds']:.0f} s)", flush=True)
    torch.save(model.state_dict(), out / "model_last.pt")
    with (out / "history.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist_rows[0]))
        w.writeheader()
        w.writerows(hist_rows)
    summary = {"name": a.name, "stage": a.stage, "seed": a.seed, "run": out.name, "n_params": cfg["n_params"], "best_epoch": best[0],
               "val_best": best[1], "val_last": hist_rows[-1] and {k[4:]: v for k, v in hist_rows[-1].items() if k.startswith("val_")},
               "train_seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"kept epoch {best[0]}: val loss {best[1]['loss']:.4f}, move mse {best[1]['move_mse']:.4f}, grip acc {best[1]['grip_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
