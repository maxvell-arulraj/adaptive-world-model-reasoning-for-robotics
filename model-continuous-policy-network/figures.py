#!/usr/bin/env python3
"""Figures of the policy ablation (``ablation/figures/``), from ``ablation/results_runs.csv`` and the run histories.

* ``overview.png``: selection score of every configuration of every stage (bar = mean over seeds, dots = seeds);
* ``bars_<stage>.png``: success on the three validation suites per configuration;
* ``curves_<stage>.png``: validation loss per epoch (mean over seeds);
* ``offline_vs_closed_loop.png``: offline validation move error against the closed-loop score, one dot per run;
* ``onpolicy_vs_closed_loop.png``: the same with the on-policy move error (states visited by the policy);
* ``dagger.png``: score per DAgger iteration, DAgger against the data-volume control (stage F);
* ``final.png``: success of the finalists on the test and held-out suites (``final/results_final.csv``).

    <test 9 venv>/bin/python figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "ablation" / "figures"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]     # fixed categorical order
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False})
MODEL_COLOR = {"mlp": PALETTE[0], "gru": PALETTE[1], "transformer": PALETTE[2]}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def groups(rows: list[dict]) -> dict:
    g: dict = {}
    for r in rows:
        g.setdefault((r["stage"], r["config"]), []).append(r)
    return g


def overview(rows):
    g = groups(rows)
    keys = sorted(g, key=lambda k: (k[0], -np.mean([r["score"] for r in g[k]])))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(keys) + 1))
    stages = sorted({k[0] for k in keys})
    for i, k in enumerate(keys):
        col = PALETTE[stages.index(k[0]) % len(PALETTE)]
        vals = [r["score"] for r in g[k]]
        ax.barh(i, np.mean(vals), color=col, height=0.7)
        ax.scatter(vals, [i] * len(vals), s=10, color=INK, zorder=3)
    ax.set_yticks(range(len(keys)), [f"{s}  {c}" for s, c in keys])
    ax.invert_yaxis()
    lo = min(r["score"] for r in rows)
    ax.set_xlim(max(0, lo - 0.05), 1.0)
    ax.set_xlabel("selection score (mean success, val_setups and val_noisy)")
    ax.set_title("All configurations, validation (bar: mean over seeds, dots: seeds)", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=150)
    plt.close(fig)


def stage_bars(rows, stage):
    g = {k: v for k, v in groups(rows).items() if k[0] == stage}
    keys = sorted(g, key=lambda k: -np.mean([r["score"] for r in g[k]]))
    suites = [("val_setups_success", "setups"), ("val_noisy_success", "noisy"), ("val_clean_success", "clean")]
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(keys) + 2), 3.4))
    w = 0.26
    for j, (col, label) in enumerate(suites):
        means = [np.mean([r[col] for r in g[k]]) for k in keys]
        stds = [np.std([r[col] for r in g[k]]) for k in keys]
        x = np.arange(len(keys)) + (j - 1) * (w + 0.02)
        ax.bar(x, means, w, yerr=stds, color=PALETTE[j], label=label, error_kw={"ecolor": MUTED, "lw": 0.8})
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], rotation=25, ha="right")
    lo = min(min(r[c] for r in rows if r["stage"] == stage) for c, _ in suites)
    ax.set_ylim(max(0, lo - 0.08), 1.0)
    ax.set_ylabel("stable success, validation")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.06), fontsize=8)
    ax.set_title(f"Stage {stage}: closed-loop success per validation suite (mean ± sd over seeds)", color=INK, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(OUT / f"bars_{stage}.png", dpi=150)
    plt.close(fig)


def stage_curves(rows, stage):
    g = {k: v for k, v in groups(rows).items() if k[0] == stage}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, k in enumerate(sorted(g)):
        curves = []
        for r in g[k]:
            h = read_csv(HERE / "train_runs" / r["run"] / "history.csv")
            curves.append([x["val_loss"] for x in h])
        if not curves:
            continue
        n = min(len(c) for c in curves)
        ax.plot(range(1, n + 1), np.mean([c[:n] for c in curves], 0), lw=2, color=PALETTE[i % len(PALETTE)], label=k[1])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (moves MSE + gripper)")
    ax.set_title(f"Stage {stage}: validation loss (mean over seeds)", color=INK, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{stage}.png", dpi=150)
    plt.close(fig)


def offline_vs_closed(rows):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, col in MODEL_COLOR.items():
        rs = [r for r in rows if r["model"] == m and r["stage"] != "F"]
        if rs:
            ax.scatter([r["val_move_mse"] for r in rs], [r["score"] for r in rs], s=18, color=col, label=m, edgecolor="white", lw=0.6)
    x, y = [r["val_move_mse"] for r in rows if r["stage"] != "F"], [r["score"] for r in rows if r["stage"] != "F"]
    if len(x) > 2:
        rho = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
        ax.text(0.98, 0.04, f"Spearman rho = {rho:.2f} ({len(x)} runs)", transform=ax.transAxes, ha="right", color=MUTED)
    ax.set_xlabel("offline validation move MSE (first action)")
    ax.set_ylabel("closed-loop selection score")
    ax.set_title("Offline error against closed-loop success (stages A to E)", color=INK, loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "offline_vs_closed_loop.png", dpi=150)
    plt.close(fig)


def onpolicy_vs_closed(rows):
    rs = [r for r in rows if r["stage"] != "F" and isinstance(r.get("onpolicy_move_mse"), float) and r["onpolicy_move_mse"] == r["onpolicy_move_mse"]]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, col in MODEL_COLOR.items():
        sel = [r for r in rs if r["model"] == m]
        if sel:
            ax.scatter([r["onpolicy_move_mse"] for r in sel], [r["score"] for r in sel], s=18, color=col, label=m, edgecolor="white", lw=0.6)
    x, y = [r["onpolicy_move_mse"] for r in rs], [r["score"] for r in rs]
    rho = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
    ax.text(0.98, 0.04, f"Spearman rho = {rho:.2f} ({len(x)} runs)", transform=ax.transAxes, ha="right", color=MUTED)
    ax.set_xlabel("on-policy move MSE (policy command against the expert label, own states)")
    ax.set_ylabel("closed-loop selection score")
    ax.set_title("On-policy error against closed-loop success (stages A to E)", color=INK, loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "onpolicy_vs_closed_loop.png", dpi=150)
    plt.close(fig)


def dagger(rows):
    spec_path = HERE / "ablation" / "stage_F.json"
    if not spec_path.exists():
        return
    spec = json.loads(spec_path.read_text())
    by = {r["config"]: [] for r in rows if r["stage"] == "F"}
    for r in rows:
        if r["stage"] == "F":
            by[r["config"]].append(r["score"])
    tags = sorted({c["name"].split("-it")[0].replace("-dagger", "").replace("-ctrl", "") for c in spec["configs"]})
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    i = 0
    for tag in tags:
        for kind, ls in (("dagger", "-"), ("ctrl", "--")):
            pts = []
            for c in spec["configs"]:
                if not c["name"].startswith(tag + "-"):
                    continue
                if c["kind"] in (kind, "base") and c["name"] in by:
                    pts.append((c["iteration"], np.mean(by[c["name"]]), np.std(by[c["name"]])))
            if len(pts) > 1:
                pts.sort()
                it, m, s = zip(*pts)
                ax.errorbar(it, m, yerr=s, color=PALETTE[(2 * i + (kind == "ctrl")) % len(PALETTE)], ls=ls, marker="o", ms=5, lw=2, capsize=3,
                            label=f"{tag} {'DAgger' if kind == 'dagger' else 'control: expert rollouts, same starts'}")
        i += 1
    ax.set_xlabel("iteration (0: behaviour cloning)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel("selection score")
    ax.set_title("Stage F: DAgger against the data-volume control", color=INK, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "dagger.png", dpi=150)
    plt.close(fig)


def final():
    rows = read_csv(HERE / "final" / "results_final.csv")
    if not rows:
        return
    suites = [k[:-8] for k in rows[0] if k.endswith("_success")]
    expert = next((r for r in rows if r["finalist"].startswith("expert")), None)
    names = [n for n in dict.fromkeys(r["finalist"] for r in rows) if not n.startswith("expert")]
    fig, axes = plt.subplots(1, len(suites), figsize=(2.6 * len(suites) + 1.6, 0.42 * len(names) + 1.4), sharey=True)
    for ax, s in zip(axes, suites):
        for i, n in enumerate(names):
            vals = [r[f"{s}_success"] for r in rows if r["finalist"] == n]
            ax.barh(i, np.mean(vals), height=0.6, color=PALETTE[0], alpha=0.35)
            ax.scatter(vals, [i] * len(vals), s=14, color=PALETTE[0], zorder=3, edgecolor="white", lw=0.5)
            ax.text(0.505, i, f"{np.mean(vals):.3f}", va="center", ha="left", fontsize=7, color=INK)
        if expert is not None:
            ax.axvline(expert[f"{s}_success"], color=MUTED, ls="--", lw=1.2)
        ax.set_xlim(0.5, 1.005)
        ax.set_title(s, color=INK, fontsize=9)
        ax.set_xlabel("stable success")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle("Finalists on the test and held-out suites (dots: seeds, bar and value: mean; dashed line: expert)", color=INK,
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "final" / "final.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_csv(HERE / "ablation" / "results_runs.csv")
    if rows:
        overview(rows)
        for s in sorted({r["stage"] for r in rows}):
            stage_bars(rows, s)
            stage_curves(rows, s)
        offline_vs_closed(rows)
        onpolicy_vs_closed(rows)
        dagger(rows)
    final()
    print(f"figures in {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
