#!/usr/bin/env python3
"""Figures of the round 9 ablation (validation only), from the saved records of every run (``telemetry.csv``,
``summary.json``, ``val_scores.npy``, ``val_rows.npz``); no network is run again. Output: ``ablation/figures/``.

* ``curves_<stage>.png``: per configuration, the validation AP per epoch (mean over the seeds, band = standard
  deviation) and the plain BCE (log loss) on train and validation, with the epochs chosen by ``smooth10``;
* ``bars_<stage>.png``: per configuration, the validation AP and the macro AP over the three failure types, and the AP
  per failure type (mean ± standard deviation over the seeds, rule ``smooth10``);
* ``history_length.png``: GRU validation AP (overall and per type) against the history length;
* ``rules_<group>.png``: the validation AP of chosen configurations under the four checkpoint rules;
* ``pr_<group>.png`` and ``calibration_<group>.png``: precision-recall curves and reliability diagrams of chosen
  configurations at their ``smooth10`` epoch (one line per seed);
* ``types_at_recall_<group>.png`` (and ``ablation/types_at_recall_<group>.csv``): at the threshold reaching 90 %
  overall validation recall, the precision and the recall of every failure type;
* ``overview.png``: AP and macro AP of key configurations across the stages (``--overview``).

    .venv/bin/python 10.training-round-9/figures_v9.py [--group finalists --configs E-gru-... E-mlp-...] [--overview A-mlp-tw ...]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "ablation" / "figures"
TYPES = (("cube_pushed", "cube pushed"), ("grip_slipped", "grip slipped"), ("slow", "slow"))
RULES = ("smooth10", "best_ap", "best_loss", "last")


def load_runs() -> dict:
    runs = defaultdict(list)
    for p in sorted((HERE / "train_runs").glob("*/summary.json")):
        s = json.loads(p.read_text())
        runs[s["config"]["name"]].append({"dir": p.parent, "summary": s, "config": s["config"]})
    return runs


def telemetry(d: Path) -> dict:
    rows = list(csv.DictReader((d / "telemetry.csv").open()))
    return {k: np.asarray([float(r[k]) for r in rows]) for k in rows[0]}


def stack(rs: list, key: str) -> np.ndarray:
    ts = [telemetry(r["dir"])[key] for r in rs]
    n = min(len(t) for t in ts)
    return np.stack([t[:n] for t in ts])


def curves(stage: str, runs: dict) -> None:
    names = [n for n, rs in runs.items() if rs[0]["config"]["stage"] == stage]
    if not names:
        return
    cols = min(3, len(names))
    nrow = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(nrow * 2, cols, figsize=(5 * cols, 5.2 * nrow), squeeze=False)
    for k, name in enumerate(sorted(names)):
        rs = runs[name]
        ax_ap, ax_l = axes[2 * (k // cols)][k % cols], axes[2 * (k // cols) + 1][k % cols]
        ap = stack(rs, "val_ap")
        x = np.arange(1, ap.shape[1] + 1)
        ax_ap.plot(x, ap.mean(0), color="tab:blue", lw=1)
        ax_ap.fill_between(x, ap.mean(0) - ap.std(0), ap.mean(0) + ap.std(0), color="tab:blue", alpha=0.2)
        for r in rs:
            ax_ap.axvline(r["summary"]["selection"]["smooth10"]["epoch"], color="tab:red", lw=0.6, alpha=0.6)
        ax_ap.set_title(name, fontsize=9)
        ax_ap.set_ylabel("validation AP")
        ax_ap.grid(alpha=0.3)
        for key, c, lab in (("train_bce_plain", "tab:green", "train"), ("val_bce_plain", "tab:orange", "validation")):
            v = stack(rs, key)
            ax_l.plot(x, v.mean(0), color=c, lw=1, label=lab)
            ax_l.fill_between(x, v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=c, alpha=0.2)
        ax_l.set_ylabel("plain BCE")
        ax_l.set_xlabel("epoch")
        ax_l.grid(alpha=0.3)
        ax_l.legend(fontsize=7)
    for k in range(len(names), nrow * cols):
        axes[2 * (k // cols)][k % cols].axis("off")
        axes[2 * (k // cols) + 1][k % cols].axis("off")
    fig.suptitle(f"Stage {stage}: validation AP and loss per epoch (mean ± std over seeds; red: smooth10 epochs)")
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{stage}.png", dpi=130)
    plt.close(fig)


def sel(rs: list, rule: str, key: str) -> np.ndarray:
    return np.asarray([r["summary"]["selection"][rule][key] for r in rs], dtype=float)


def bars(stage: str, runs: dict) -> None:
    names = sorted((n for n, rs in runs.items() if rs[0]["config"]["stage"] == stage), key=lambda n: -sel(runs[n], "smooth10", "val_ap").mean())
    if not names:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(max(8, 1.6 * len(names) + 4), 4.2))
    x = np.arange(len(names))
    for off, key, lab in ((-0.2, "val_ap", "AP"), (0.2, "val_ap_macro", "macro AP (3 types)")):
        v = [sel(runs[n], "smooth10", key) for n in names]
        a1.bar(x + off, [m.mean() for m in v], 0.4, yerr=[m.std() for m in v], capsize=3, label=lab)
    for j, (t, lab) in enumerate(TYPES):
        v = [sel(runs[n], "smooth10", f"val_ap_{t}") for n in names]
        a2.bar(x + (j - 1) * 0.27, [m.mean() for m in v], 0.27, yerr=[m.std() for m in v], capsize=2, label=lab)
    for a, title in ((a1, "validation AP"), (a2, "validation AP per failure type")):
        a.set_xticks(x, names, rotation=30, ha="right", fontsize=8)
        a.set_ylim(0, 1)
        a.grid(axis="y", alpha=0.3)
        a.legend(fontsize=8)
        a.set_title(title, fontsize=10)
    fig.suptitle(f"Stage {stage} (rule smooth10, mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(OUT / f"bars_{stage}.png", dpi=130)
    plt.close(fig)


def history_length(runs: dict) -> None:
    pts = {}
    for n, rs in runs.items():
        c = rs[0]["config"]
        if c["model"] == "gru" and c["type_weights"] and c["gru_hidden"] == 32 and c["gru_layers"] == 1 and c["pooling"] == "last" \
                and c["hidden"] == [128, 64] and c["stage"] in ("A", "B1", "B2") and abs(c["dropout"] - 0.1) < 1e-9 and c["lr"] == 1e-3:
            pts[c["history_len"]] = rs
    if len(pts) < 2:
        return
    h = sorted(pts)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for key, lab, st in (("val_ap", "AP", "-o"), ("val_ap_macro", "macro AP", "--o")) + tuple((f"val_ap_{t}", f"AP {lab}", ":.") for t, lab in TYPES):
        m = np.asarray([sel(pts[k], "smooth10", key).mean() for k in h])
        s = np.asarray([sel(pts[k], "smooth10", key).std() for k in h])
        ax.errorbar(h, m, yerr=s, fmt=st, capsize=3, label=lab)
    ax.set_xlabel("history length (stored steps read by the GRU)")
    ax.set_ylabel("validation AP (rule smooth10)")
    ax.set_xticks(h)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("GRU: validation AP against the history length (mean ± std over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "history_length.png", dpi=130)
    plt.close(fig)


def rules_fig(group: str, names: list, runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(names) + 2), 4))
    x = np.arange(len(names))
    for j, rule in enumerate(RULES):
        v = [sel(runs[n], rule, "val_ap") for n in names]
        ax.bar(x + (j - 1.5) * 0.2, [m.mean() for m in v], 0.2, yerr=[m.std() for m in v], capsize=2, label=rule)
    ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("validation AP")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Validation AP under the four checkpoint rules (mean ± std over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"rules_{group}.png", dpi=130)
    plt.close(fig)


def pr_and_calibration(group: str, names: list, runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    for k, n in enumerate(names):
        color = plt.cm.tab10(k)
        for j, r in enumerate(runs[n]):
            e = r["summary"]["selection"]["smooth10"]["epoch"]
            p = np.load(r["dir"] / "val_scores.npy")[e - 1].astype(float)
            y = np.load(r["dir"] / "val_rows.npz")["y"]
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, color=color, lw=1, alpha=0.7, label=n if j == 0 else None)
            edges = np.linspace(0, 1, 11)
            b = np.clip(np.digitize(p, edges) - 1, 0, 9)
            xs = [p[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
            ys = [y[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
            ax2.plot(xs, ys, "o-", color=color, lw=1, ms=3, alpha=0.7, label=n if j == 0 else None)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Validation precision-recall at the smooth10 epoch (one line per seed)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax2.set_xlabel("mean score in the bin")
    ax2.set_ylabel("share of problem windows in the bin")
    ax2.set_title("Validation reliability (bins of 0.1 with at least 5 rows)", fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7)
    for f, name in ((fig, "pr"), (fig2, "calibration")):
        f.tight_layout()
        f.savefig(OUT / f"{name}_{group}.png", dpi=130)
        plt.close(f)


def overview(names: list, runs: dict) -> None:
    """AP and macro AP of key configurations across the stages, in the order given."""
    names = [n for n in names if n in runs]
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(names) + 3), 4.4))
    x = np.arange(len(names))
    for off, key, lab in ((-0.2, "val_ap", "AP"), (0.2, "val_ap_macro", "macro AP (3 types)")):
        v = [sel(runs[n], "smooth10", key) for n in names]
        ax.bar(x + off, [m.mean() for m in v], 0.4, yerr=[m.std() for m in v], capsize=3, label=lab)
    ax.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.4, 0.95)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Key configurations of every stage: validation AP (rule smooth10, mean ± std over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=130)
    plt.close(fig)


def types_at_recall(group: str, names: list, runs: dict, target: float = 0.9) -> None:
    """Per configuration and seed, at the smooth10 epoch: the largest score threshold whose overall validation recall
    reaches ``target`` (the score of the positive row at that rank, however small); the recall of every failure type,
    the precision and the share of rows flagged at that threshold."""
    rows = []
    for n in names:
        for r in runs[n]:
            e = r["summary"]["selection"]["smooth10"]["epoch"]
            p = np.load(r["dir"] / "val_scores.npy")[e - 1].astype(float)
            vr = np.load(r["dir"] / "val_rows.npz")
            y, t = vr["y"], vr["type"]
            pos = np.sort(p[y == 1])[::-1]                  # exact threshold: the score of the positive at the target recall
            thr = float(pos[int(np.ceil(target * len(pos))) - 1])
            row = {"config": n, "seed": r["config"]["seed"], "epoch": e, "threshold": thr, "recall": float((p[y == 1] >= thr).mean()),
                   "precision": float(y[p >= thr].mean()) if (p >= thr).any() else float("nan"), "flagged": float((p >= thr).mean())}
            row.update({f"recall_{k}": float((p[t == k] >= thr).mean()) for k, _ in TYPES})
            rows.append(row)
    with (OUT.parent / f"types_at_recall_{group}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(names) + 2), 4))
    x = np.arange(len(names))
    keys = [("precision", "precision")] + [(f"recall_{k}", f"recall {lab}") for k, lab in TYPES]
    for j, (k, lab) in enumerate(keys):
        v = [np.asarray([r[k] for r in rows if r["config"] == n]) for n in names]
        ax.bar(x + (j - 1.5) * 0.2, [m.mean() for m in v], 0.2, yerr=[m.std() for m in v], capsize=2, label=lab)
    ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"At the threshold reaching {target:.0%} overall validation recall (smooth10 epoch, mean ± std over seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"types_at_recall_{group}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default=None)
    parser.add_argument("--configs", nargs="*", default=[])
    parser.add_argument("--overview", nargs="*", default=[], help="key configurations for overview.png, in order")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for st in sorted({rs[0]["config"]["stage"] for rs in runs.values()}):
        curves(st, runs)
        bars(st, runs)
    history_length(runs)
    if args.group and args.configs:
        names = [n for n in args.configs if n in runs]
        rules_fig(args.group, names, runs)
        pr_and_calibration(args.group, names, runs)
        types_at_recall(args.group, names, runs)
    if args.overview:
        overview(args.overview, runs)
    print(f"figures in {OUT}: {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
