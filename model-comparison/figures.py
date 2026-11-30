#!/usr/bin/env python3
"""Figures of the comparison (``results/figures/``), from the same runs as ``analyse.py``.

1. ``success.png``: stable successes per scene set and model (grouped bars, counts over runs);
2. ``step_time.png``: step time per model, p50 (dot) and p5 to p95 (line), log scale;
3. ``episode_time.png``: episode time per model, same layout;
4. ``adaptive_share.png``: router + computed path, share of executed steps per scene set;
4b. ``plan_effects.png``: what one world-model plan does (approach: gripper closer to the cube; cube lifted: cube
   dropped), windows of 5 router steps as the reference;
4c. ``gripper_far.png``: share of steps with the gripper more than 5 cm from the cube that command the fingers to close;
5. ``errors.png``: failed runs per model and error label (single-hue cells with the counts written in).

Colours: the categorical order of the reference palette (one colour per model, the same in every figure; the expert is
gray). Needs matplotlib: run with the experiment 5 venv.

    ../experiments/5.router-confidence-network/.venv/bin/python figures.py
"""
from __future__ import annotations

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyse as an  # noqa: E402

COLORS = {"expert": "#8c8b86", "router": "#2a78d6", "adaptive": "#eb6834", "continuous": "#1baf7a", "lewm": "#eda100", "fast_lewm": "#e87ba4"}
SHORT = {"expert": "Expert", "router": "Router alone", "adaptive": "Router + computed path", "continuous": "Continuous policy",
         "lewm": "LeWM + CEM", "fast_lewm": "Fast LeWM + CEM"}
SET_NAMES = {"single_clean": "One cube, clean", "single_disturbed": "One cube, disturbed", "two_cube": "Two cubes"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x" if ax.get_xscale() == "log" else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    scenes, expert, rows, per = an.collect()
    out = an.OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sid_set = {s["id"]: an.set_of(s) for s in scenes}
    models = [m for m in an.MODELS if any("error" not in v for v in per[m].values())]

    # 1. success
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    groups = ["expert", *models]
    w = 0.8 / len(groups)
    for i, m in enumerate(groups):
        vals, ns = [], []
        for st in an.SETS:
            if m == "expert":
                r = [x for k, x in expert.items() if sid_set.get(k) == st]
                vals.append(sum(x["stable_success"] for x in r)); ns.append(len(r))
            else:
                r = [v for k, v in per[m].items() if "error" not in v and sid_set[k] == st]
                vals.append(sum(v["stable_success"] for v in r)); ns.append(len(r))
        rate = [v / n if n else 0 for v, n in zip(vals, ns)]
        x = np.arange(len(an.SETS)) + (i - (len(groups) - 1) / 2) * w
        ax.bar(x, rate, width=w * 0.9, color=COLORS[m], label=SHORT[m], edgecolor=SURFACE, linewidth=1)
        for xi, r, v, n in zip(x, rate, vals, ns):
            ax.text(xi, r + 0.015, f"{v}/{n}", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)
    ax.set_xticks(range(len(an.SETS)), [SET_NAMES[s] for s in an.SETS])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25 %", "50 %", "75 %", "100 %"])
    ax.set_ylabel("stable success", color=MUTED)
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(out / "success.png", dpi=150)
    plt.close(fig)

    # 2. and 3. step and episode time
    for name, getter, unit, scale in (("step_time", lambda v: v["step_seconds"]["all"], "ms", 1000.0), ("episode_time", lambda v: [v["wall_seconds"]], "s", 1.0)):
        fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=SURFACE)
        ax.set_xscale("log")
        ends = []
        for i, m in enumerate(models[::-1]):
            x = np.asarray([t for v in per[m].values() if "error" not in v for t in getter(v)]) * scale
            if not len(x):
                continue
            p5, p50, p95 = np.percentile(x, [5, 50, 95])
            ends += [p5, p95]
            ax.plot([p5, p95], [i, i], color=COLORS[m], linewidth=2, solid_capstyle="round")
            ax.plot([p50], [i], "o", color=COLORS[m], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            # numbers in one column to the right of the plot area, so long labels never run past the figure edge
            ax.text(1.02, i, f"p50 {p50:,.1f} · p95 {p95:,.1f} · mean {x.mean():,.1f} {unit}", va="center", fontsize=8, color=MUTED,
                    transform=ax.get_yaxis_transform(), clip_on=False)
        ax.set_yticks(range(len(models)), [SHORT[m] for m in models[::-1]], color=INK)
        ax.set_xlabel(("step time (decision + simulator), " if name == "step_time" else "episode time (set-up to settled), ") + unit + ", log scale", color=MUTED)
        ax.set_xlim(min(ends) / 1.5, max(ends) * 1.5)
        style(ax)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)

    # 4. adaptive share
    ad = per.get("adaptive", {})
    if any("error" not in v for v in ad.values()):
        fig, ax = plt.subplots(figsize=(8, 2.6), facecolor=SURFACE)
        for i, st in enumerate(an.SETS[::-1]):
            r = [v for k, v in ad.items() if "error" not in v and sid_set[k] == st]
            a1, a2 = sum(v["system1_steps"] for v in r), sum(v["world_model_steps"] for v in r)
            tot = max(1, a1 + a2)
            ax.barh(i, a1 / tot, color=COLORS["router"], edgecolor=SURFACE, linewidth=2, label="router (System 1)" if i == 0 else None)
            ax.barh(i, a2 / tot, left=a1 / tot, color=COLORS["adaptive"], edgecolor=SURFACE, linewidth=2, label="computed path (LeWM + CEM)" if i == 0 else None)
            ax.text(1.01, i, f"{100 * a2 / tot:.1f} % computed path ({a2} of {a1 + a2} steps, {sum(1 for v in r if v['plans'])} of {len(r)} runs with a hand-over)",
                    va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(an.SETS)), [SET_NAMES[s] for s in an.SETS[::-1]], color=INK)
        ax.set_xlim(0, 1.9)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50 %", "100 %"])
        style(ax)
        ax.grid(False)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.3, 1.3))
        fig.tight_layout()
        fig.savefig(out / "adaptive_share.png", dpi=150)
        plt.close(fig)

    # 4b. plan effects: share of 5-step windows that bring the gripper closer during the approach, share that drop a lifted cube
    eff_models = [m for m in ("router", "adaptive", "lewm", "fast_lewm") if any("error" not in v and v["effects"] for v in per[m].values())]
    if eff_models:
        fig, axes = plt.subplots(1, 2, figsize=(9, 0.9 + 0.5 * len(eff_models)), facecolor=SURFACE, sharey=True)
        panels = (("approach (fingers open)", lambda e: e["gripper_cube_cm"] <= -1, "approach (fingers open):\ngripper 1 cm or more closer to the cube"),
                  ("cube lifted", lambda e: e["dropped"], "cube lifted:\ncube dropped"))
        for ax, (sit, test, title) in zip(axes, panels):
            for i, m in enumerate(eff_models[::-1]):
                r = [e for v in per[m].values() if "error" not in v for e in v["effects"] if e["situation"] == sit]
                share = float(np.mean([bool(test(e)) for e in r])) if r else 0.0
                ax.barh(i, share, height=0.6, color=COLORS[m], edgecolor=SURFACE, linewidth=2)
                ax.text(share + 0.02, i, f"{100 * share:.0f} % of {len(r)}" if r else "no window", va="center", fontsize=8, color=MUTED)
            ax.set_xlim(0, 1.25)
            ax.set_xticks([0, 0.5, 1.0], ["0", "50 %", "100 %"])
            ax.set_title(title, fontsize=9, color=MUTED, loc="left")
            style(ax)
            ax.grid(False)
        axes[0].set_yticks(range(len(eff_models)), [SHORT[m] + (" (5 router steps)" if m == "router" else " (one plan)") for m in eff_models[::-1]], color=INK)
        fig.tight_layout()
        fig.savefig(out / "plan_effects.png", dpi=150)
        plt.close(fig)

    # 4c. gripper command far from the cube (> 5 cm): share of steps that close the fingers, per driver
    rows_g = []
    for m, b, name in (("router", "system1", "Router alone"), ("adaptive", "system1", "Router + computed path: router steps"),
                       ("adaptive", "world_model", "Router + computed path: computed-path steps"), ("continuous", "policy", "Continuous policy"),
                       ("lewm", "policy", "LeWM + CEM"), ("fast_lewm", "policy", "Fast LeWM + CEM")):
        x = [g for v in per[m].values() if "error" not in v for g in v["far_gripper"].get(b, [])]
        if x:
            rows_g.append((name, COLORS["router" if b == "system1" else m], float(np.mean([g > 0 for g in x])), len(x)))
    if rows_g:
        fig, ax = plt.subplots(figsize=(8, 0.8 + 0.45 * len(rows_g)), facecolor=SURFACE)
        for i, (name, col, share, n) in enumerate(rows_g[::-1]):
            ax.barh(i, share, height=0.6, color=col, edgecolor=SURFACE, linewidth=2)
            ax.text(share + 0.015, i, f"{100 * share:.1f} % of {n:,} steps", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(rows_g)), [r[0] for r in rows_g[::-1]], color=INK, fontsize=9)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50 %", "100 %"])
        ax.set_title("gripper more than 5 cm from the cube:\nshare of steps that command the fingers to close", fontsize=9, color=MUTED, loc="left")
        style(ax)
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(out / "gripper_far.png", dpi=150)
        plt.close(fig)

    # 5. error labels
    def base(lab: str) -> str:                       # "cube 1: grasp_missed" -> "grasp_missed" (the cube stays in the tables)
        return lab.split(": ", 1)[-1]

    labels = Counter(base(v["label"]) for m in models for v in per[m].values() if "error" not in v and not v["stable_success"])
    if labels:
        labs = [lab for lab, _ in labels.most_common()]
        mat = np.array([[sum(1 for v in per[m].values() if "error" not in v and not v["stable_success"] and base(v["label"]) == lab) for lab in labs]
                        for m in models])
        fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(labs), 0.6 + 0.55 * len(models)), facecolor=SURFACE)
        ax.imshow(mat, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#184f95"]), aspect="auto", vmin=0, vmax=max(1, mat.max()))
        for i in range(len(models)):
            for j in range(len(labs)):
                ax.text(j, i, str(mat[i, j]) if mat[i, j] else "", ha="center", va="center", fontsize=9,
                        color="#ffffff" if mat[i, j] > 0.55 * mat.max() else INK)
        ax.set_xticks(range(len(labs)), [lab.replace(": ", ":\n").replace("_", " ") for lab in labs], fontsize=7, color=INK, rotation=30, ha="right")
        ax.set_yticks(range(len(models)), [SHORT[m] for m in models], fontsize=9, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("failed runs per error label", fontsize=9, color=MUTED, loc="left")
        fig.tight_layout()
        fig.savefig(out / "errors.png", dpi=150)
        plt.close(fig)
    print("figures in", out)


if __name__ == "__main__":
    main()
