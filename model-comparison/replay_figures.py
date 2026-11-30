#!/usr/bin/env python3
"""Figures of the short-task replay evaluation (``replay/results/figures/``), from ``replay/results/summary.json``
(``replay_analyse.py``) and the task / run files.

1. ``replay_cost.png``: total controller computation over the first 25 steps of a task, per system: p50 (dot),
   p5 to p95 (line), mean written next to it; log scale; one panel per scene kind;
2. ``replay_plan_call.png``: time of one planning call (adaptive reasoning system: one router decision, or router + gate + CEM
   on a hand-over; world models: one CEM plan of 25 steps), same layout;
3. ``replay_reach.png``: share of tasks whose goal check holds by step k (1 to 50), world models; the adaptive reasoning
   system is drawn as a dashed reference (100 % by step 25 by construction: the goals are its own states);
4. ``replay_examples.png`` (one cube) and ``replay_examples_two.png`` (two cubes): a few tasks (rows): restored start,
   fixed goal, LeWM and fast LeWM frames at step 25.

Colours: the entity colours of the full-task comparison figures (adaptive reasoning system = "Router + computed path" orange,
LeWM yellow, fast LeWM magenta); every mark is also labelled directly and the systems use different marker shapes,
since orange and yellow are close. Needs matplotlib: run with the experiment 5 venv.

    ../experiments/5.router-confidence-network/.venv/bin/python replay_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPLAY = HERE / "replay"
OUT = REPLAY / "results" / "figures"
SYSTEMS = ["integrated", "lewm", "fast_lewm"]
COLORS = {"integrated": "#eb6834", "lewm": "#eda100", "fast_lewm": "#e87ba4"}
MARKERS = {"integrated": "o", "lewm": "s", "fast_lewm": "D"}
NAMES = {"integrated": "Adaptive reasoning system\n(router + gate + computed path)", "lewm": "LeWM + CEM", "fast_lewm": "Fast LeWM + CEM"}
SHORT = {"integrated": "Adaptive reasoning system", "lewm": "LeWM + CEM", "fast_lewm": "Fast LeWM + CEM"}
KINDS = {"single": "One cube", "two": "Two cubes"}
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


def range_plot(summary: dict, key: str, title: str, xlabel: str, path: Path) -> None:
    kinds = [k for k in KINDS if k in summary["kinds"]]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 3.0), facecolor=SURFACE, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        ax.set_xscale("log")
        res = summary["kinds"][kind]
        systems = [s for s in SYSTEMS if s in res and res[s].get(key)]
        for i, s in enumerate(systems):
            v = np.asarray(res[s][key], float)
            y = len(systems) - 1 - i
            lo, mid, hi = np.percentile(v, [5, 50, 95])
            ax.plot([lo, hi], [y, y], color=COLORS[s], linewidth=2, solid_capstyle="round")
            ax.plot([mid], [y], marker=MARKERS[s], markersize=8, color=COLORS[s], markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(f"mean {v.mean():.3g} s", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(systems)))
        ax.set_yticklabels([NAMES[s] for s in reversed(systems)], fontsize=8.5, color=INK)
        ax.set_ylim(-0.6, len(systems) - 0.4)
        style(ax)
        lo_all = min(np.percentile(res[s][key], 5) for s in systems)
        hi_all = max(np.percentile(res[s][key], 95) for s in systems)
        ax.set_xlim(lo_all / 2, hi_all * 12)
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
        ax.set_title(f"{KINDS[kind]} ({res['tasks']} tasks)", fontsize=10, color=INK, loc="left")
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Dot: p50; line: p5 to p95. Controller computation only (loading, task preparation, rendering and simulator steps left out).",
             fontsize=8, color=MUTED, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def reach_plot(summary: dict, path: Path) -> None:
    kinds = [k for k in KINDS if k in summary["kinds"]]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 3.3), facecolor=SURFACE, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        res = summary["kinds"][kind]
        k = np.arange(1, 51)
        finals = {s: 100.0 * res[s]["attain"]["curve"][-1] / res[s]["attain"]["n"] for s in ("lewm", "fast_lewm") if s in res and "attain" in res[s]}
        lower = min(finals, key=finals.get) if len(finals) == 2 else None
        for s in SYSTEMS:
            if s not in res or "attain" not in res[s]:
                continue
            a = res[s]["attain"]
            share = 100.0 * np.asarray(a["curve"], float) / a["n"]
            ls = "--" if s == "integrated" else "-"
            ax.plot(k, share, color=COLORS[s], linewidth=2, linestyle=ls)
            ax.plot([k[-1]], [share[-1]], marker=MARKERS[s], markersize=8, color=COLORS[s], markeredgecolor=SURFACE, markeredgewidth=2)
            label = SHORT[s] + (" (by construction)" if s == "integrated" else "")
            dy = -15 if s == lower else 8                    # the lower world-model curve is labelled below its end, the other above
            ax.annotate(f"{label}: {share[-1]:.0f} %", (k[-1], share[-1]), xytext=(-8, dy), textcoords="offset points",
                        ha="right", fontsize=8.5, color=INK)
        ax.axvline(25, color=GRID, linewidth=1)
        ax.text(25.8, 60, "goal step (25)", fontsize=8, color=MUTED, ha="left")
        ax.set_xlim(0, 51)
        ax.set_ylim(0, 105)
        ax.set_xlabel("executed steps", fontsize=9, color=MUTED)
        ax.set_ylabel("tasks with the goal reached (%)", fontsize=9, color=MUTED)
        ax.set_title(f"{KINDS[kind]} ({res['tasks']} tasks)", fontsize=10, color=INK, loc="left")
        style(ax)
    fig.suptitle("Goal attainment (diagnostic): goals generated by the adaptive reasoning system", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def examples(path: Path, ids: list[str]) -> None:
    index = {t["id"]: t for t in json.loads((REPLAY / "tasks.json").read_text())["tasks"]}
    rows = [i for i in ids if (REPLAY / "runs" / "lewm" / "frames" / f"{i.replace('@', '_')}.npz").exists()
            and (REPLAY / "runs" / "fast_lewm" / "frames" / f"{i.replace('@', '_')}.npz").exists()]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2.15 * len(rows)), facecolor=SURFACE, squeeze=False)
    heads = ["restored start", "fixed goal (adaptive reasoning system, +25 steps)", "LeWM + CEM, step 25", "fast LeWM + CEM, step 25"]
    for r, tid in enumerate(rows):
        stem = tid.replace("@", "_")
        task = np.load(REPLAY / "tasks" / f"{stem}.npz")
        out = {}
        for s in ("lewm", "fast_lewm"):
            run = json.loads((REPLAY / "runs" / s / f"{stem}.json").read_text())
            out[s] = (np.load(REPLAY / "runs" / s / "frames" / f"{stem}.npz")["frame_25"], run["first_reach"])
        imgs = [task["start_frame"], task["goal_frame"], out["lewm"][0], out["fast_lewm"][0]]
        for c, img in enumerate(imgs):
            ax = axes[r][c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(heads[c], fontsize=8, color=INK)
            if c >= 2:
                fr = out["lewm" if c == 2 else "fast_lewm"][1]
                ax.set_xlabel("goal reached at step " + str(fr) if fr else "goal not reached in 50 steps", fontsize=7.5, color=MUTED)
        t = index[tid]
        axes[r][0].set_ylabel(f"{tid}\n{t['phase_start']}\n-> {t['phase_goal']}", fontsize=7, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REPLAY / "results" / "summary.json").read_text())
    range_plot(summary, "total_first25_values", "Total controller computation over the first 25 steps of a replay task", "seconds (log scale)",
               OUT / "replay_cost.png")
    range_plot(summary, "plan_call_values", "Time of one planning call", "seconds (log scale)", OUT / "replay_plan_call.png")
    reach_plot(summary, OUT / "replay_reach.png")
    examples(OUT / "replay_examples.png", summary.get("examples", []))
    examples(OUT / "replay_examples_two.png", summary.get("examples_two", []))
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
