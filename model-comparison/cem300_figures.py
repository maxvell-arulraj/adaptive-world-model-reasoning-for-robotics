#!/usr/bin/env python3
"""Figures of the CEM 300 rerun (``cem300/results/figures/``), every system at the same step caps (160 / 250):

1. ``cem300_success.png``: stable successes per scene set and system (grouped bars, share with the counts written in);
2. ``cem300_step_time.png``: step time per system (decision + simulator step), p50 (mark) and p5 to p95 (line), log
   scale, mean written next to it;
3. ``cem300_planning_step.png``: computation of one planning step (decision part only): router alone (every step),
   the adaptive reasoning system's hand-over step with CEM 900 and with CEM 300, one LeWM / fast LeWM plan, one continuous
   policy call; same layout;
4. ``cem300_handover_scenes.png``: the 20 scenes with a hand-over: step at which each version succeeds (filled mark)
   or the cap without success (open mark), router alone as the reference;
5. ``cem300_replay_cost.png``: two-cube replay, total controller computation over the first 25 steps of a task, on the
   tasks from the CEM 900 runs (``replay/``) and from the CEM 300 runs (``cem300/replay/``).

Colours: the entity colours of the full-task comparison figures (``figures.py``); the CEM 300 version takes violet
(categorical slot 7): slot 6 (green) sits too close to the orange of the CEM 900 version for protan vision (OKLab
Delta E 3.2, floor 6), violet clears every neighbouring pair of the bar order (worst 9.1 CVD, 19.6 normal vision).
Violet and the router's blue are close (4.5), so they are never neighbours, every mark is also labelled directly and
the systems use different marker shapes. Needs matplotlib: run with the experiment 5 venv.

    ../experiments/5.router-confidence-network/.venv/bin/python cem300_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import cem300_analyse as ca  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ca.OUT / "figures"
ORDER = ["router", "adaptive", "adaptive300", "continuous", "lewm", "fast_lewm"]
COLORS = {"router": "#2a78d6", "adaptive": "#eb6834", "adaptive300": "#6250d6", "continuous": "#1baf7a", "lewm": "#eda100", "fast_lewm": "#e87ba4"}
MARKERS = {"router": "o", "adaptive": "s", "adaptive300": "D", "continuous": "^", "lewm": "v", "fast_lewm": "h"}
SHORT = {"router": "Router alone", "adaptive": "Adaptive reasoning system, CEM 900", "adaptive300": "Adaptive reasoning system, CEM 300", "continuous": "Continuous policy",
         "lewm": "LeWM + CEM", "fast_lewm": "Fast LeWM + CEM"}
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


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def step_records() -> dict:
    """Per system: (step seconds, decision seconds, kind) of every model-driven step before the cap, all 81 scenes."""
    trivial = {r["scene"] for r in csv.DictReader(open(HERE / "results" / "runs.csv")) if r.get("trivial") == "True"}
    scenes = [sc for sc in json.loads((HERE / "scenes_v1.json").read_text())["scenes"] if sc["id"] not in trivial]
    out = {m: [] for m in ORDER}
    for m, _, folder in ca.SYSTEMS:
        for sc in scenes:
            f = folder / sc["id"] / f"{sc['id']}.json"
            if not f.exists():
                continue
            for x in json.loads(f.read_text())["states"]:
                if x.get("settle") or "action" not in x or x.get("step", 0) >= ca.CAPS[sc["kind"]]:
                    continue
                b = x.get("branch")
                if b not in ("system1", "world_model", "policy"):
                    continue
                tm = x["timing"]
                dec = sum(tm.get(k, 0) for k in ("next_action_seconds", "movement_seconds", "network_seconds", "plan_seconds", "policy_seconds"))
                if b == "system1":
                    kind = "router"
                elif b == "world_model":
                    kind = "wm_committed" if x["world_model"]["committed"] else "wm_plan"
                else:
                    kind = "policy_plan" if (x.get("policy") or {}).get("planned") else "policy_step"
                out[m].append((tm["step_seconds"], dec, kind))
    return out


def range_rows(ax, rows: list) -> None:
    """rows: (system key, label, values); top to bottom."""
    n = len(rows)
    for i, (m, label, v) in enumerate(rows):
        v = np.asarray(v, float)
        y = n - 1 - i
        lo, mid, hi = np.percentile(v, [5, 50, 95])
        ax.plot([lo, hi], [y, y], color=COLORS[m], linewidth=2, solid_capstyle="round")
        ax.plot([mid], [y], marker=MARKERS[m], markersize=10, color=COLORS[m], markeredgecolor=SURFACE, markeredgewidth=1.5)
        mean = v.mean()
        txt = f"mean {mean * 1000:.1f} ms" if mean < 1 else f"mean {mean:.2f} s"
        ax.annotate(txt, (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([label for _, label, _ in reversed(rows)], fontsize=8.5, color=INK)
    ax.set_ylim(-0.6, n - 0.4)


def success_fig() -> None:
    rows = list(csv.DictReader(open(ca.OUT / "runs.csv")))
    sets = [s for s, _ in ca.SETS] + ["all"]
    names = dict(ca.SETS) | {"all": "All 81 scenes"}
    fig, ax = plt.subplots(figsize=(10.5, 4.4), facecolor=SURFACE)
    w = 0.8 / len(ORDER)
    for i, m in enumerate(ORDER):
        for g, st in enumerate(sets):
            r = [x for x in rows if x["system"] == m and (st == "all" or x["set"] == st)]
            k, n = sum(x["stable_success_capped"] == "True" for x in r), len(r)
            share = 100.0 * k / n if n else 0
            xpos = g - 0.4 + w * (i + 0.5)
            ax.bar(xpos, max(share, 0.6), width=w, color=COLORS[m], edgecolor=SURFACE, linewidth=1.5,
                   label=SHORT[m] if g == 0 else None)
            ax.text(xpos, max(share, 0.6) + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=6.8, color=INK, rotation=90)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([names[s] for s in sets], fontsize=9, color=INK)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("stable successes (% of runs)", fontsize=9, color=MUTED)
    style(ax)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.13), handlelength=1.2, columnspacing=1.2)
    fig.suptitle(f"Stable success, same step caps for every model ({ca.CAPS['single']} steps one cube, {ca.CAPS['two']} two cubes)",
                 fontsize=11, color=INK, x=0.01, ha="left", y=1.05)
    fig.text(0.01, -0.03, "Counts written on the bars. LeWM + CEM and fast LeWM + CEM: 0 in every set (bars at the baseline).",
             fontsize=8, color=MUTED, ha="left")
    fig.tight_layout()
    save(fig, "cem300_success.png")


def step_time_fig(rec: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURFACE)
    ax.set_xscale("log")
    range_rows(ax, [(m, SHORT[m], [s for s, _, _ in rec[m]]) for m in ORDER])
    style(ax)
    ax.set_xlim(0.002, 30)
    ax.set_xlabel("seconds per step (log scale)", fontsize=9, color=MUTED)
    fig.suptitle("Step time (decision + simulator step), all 81 scenes, steps before the caps", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.04, "Mark: p50; line: p5 to p95. The world models plan on 1 step in 5 and replay the plan on the other 4, hence the wide range.",
             fontsize=8, color=MUTED, ha="left")
    fig.tight_layout()
    save(fig, "cem300_step_time.png")


def planning_fig(rec: dict) -> None:
    rows = [("router", "Router alone: one step (router questions + gate)", [d for _, d, k in rec["router"] if k == "router"]),
            ("adaptive", "Adaptive reasoning system, CEM 900: hand-over step\n(router + gate + CEM 900, plan of 5 steps)", [d for _, d, k in rec["adaptive"] if k == "wm_plan"]),
            ("adaptive300", "Adaptive reasoning system, CEM 300: hand-over step\n(router + gate + CEM 300, plan of 5 steps)", [d for _, d, k in rec["adaptive300"] if k == "wm_plan"]),
            ("continuous", "Continuous policy: one call", [d for _, d, k in rec["continuous"] if k == "policy_step"]),
            ("lewm", "LeWM + CEM: one plan (CEM 300, 5 steps used)", [d for _, d, k in rec["lewm"] if k == "policy_plan"]),
            ("fast_lewm", "Fast LeWM + CEM: one plan (CEM 300, 5 steps used)", [d for _, d, k in rec["fast_lewm"] if k == "policy_plan"])]
    fig, ax = plt.subplots(figsize=(8.6, 3.9), facecolor=SURFACE)
    ax.set_xscale("log")
    range_rows(ax, rows)
    style(ax)
    ax.set_xlim(0.0001, 40)
    ax.set_xlabel("seconds per planning step, decision part only (log scale)", fontsize=9, color=MUTED)
    fig.suptitle("One planning step, all 81 scenes, steps before the caps", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.04, "Mark: p50; line: p5 to p95. Simulator step left out. Between two plans the adaptive reasoning system and the world models "
             "replay the plan (a few ms per step).", fontsize=8, color=MUTED, ha="left")
    fig.tight_layout()
    save(fig, "cem300_planning_step.png")


def handover_fig() -> None:
    rows = list(csv.DictReader(open(ca.OUT / "runs.csv")))
    by = {(r["system"], r["scene"]): r for r in rows}
    summary = json.loads((ca.OUT / "summary.json").read_text())
    scenes = summary["handover_scenes_v3"]
    kinds = [("s", "One cube, disturbed", ca.CAPS["single"]), ("t", "Two cubes", ca.CAPS["two"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [9, 11]})
    offs = {"router": 0.25, "adaptive": 0.0, "adaptive300": -0.25}
    for ax, (pre, title, cap) in zip(axes, kinds):
        sc = [s for s in scenes if s.startswith(pre)]
        for i, s in enumerate(sc):
            y = len(sc) - 1 - i
            for m in ("router", "adaptive", "adaptive300"):
                r = by[(m, s)]
                ok = r["stable_success_capped"] == "True"
                x = min(int(r["steps"]), cap)
                ax.plot([x], [y + offs[m]], marker=MARKERS[m], markersize=7, linestyle="none",
                        color=COLORS[m] if ok else SURFACE, markeredgecolor=COLORS[m], markeredgewidth=1.6)
        ax.axvline(cap, color=MUTED, linewidth=1, linestyle=":")
        ax.text(cap, len(sc) - 0.35, f"cap {cap}", fontsize=8, color=MUTED, ha="right", va="bottom")
        ax.set_yticks(range(len(sc)))
        ax.set_yticklabels(list(reversed(sc)), fontsize=8, color=INK)
        ax.set_ylim(-0.6, len(sc) - 0.1)
        ax.set_xlim(0, cap * 1.04)
        ax.set_xlabel("steps", fontsize=9, color=MUTED)
        ok_n = {m: sum(by[(m, s)]["stable_success_capped"] == "True" for s in sc) for m in ("router", "adaptive", "adaptive300")}
        ax.set_title(f"{title} ({len(sc)} scenes)\nsuccesses: router alone {ok_n['router']}, CEM 900 {ok_n['adaptive']}, CEM 300 {ok_n['adaptive300']}",
                     fontsize=9.5, color=INK, loc="left")
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    handles = [plt.Line2D([], [], marker=MARKERS[m], linestyle="none", color=COLORS[m], markeredgecolor=COLORS[m], markersize=7, label=SHORT[m])
               for m in ("router", "adaptive", "adaptive300")]
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", color=SURFACE, markeredgecolor=MUTED, markersize=7, label="open mark: no success by the cap"))
    fig.legend(handles=handles, ncol=4, fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 1.0))
    fig.suptitle("The 20 scenes where the adaptive reasoning system hands over to the computed path: step of the stable success",
                 fontsize=11, color=INK, x=0.01, ha="left", y=1.06)
    fig.tight_layout()
    save(fig, "cem300_handover_scenes.png")


def replay_fig() -> None:
    sets = [("CEM 900 runs (replay/)", HERE / "replay" / "results" / "summary.json", "adaptive"),
            ("CEM 300 runs (cem300/replay/)", ca.C / "replay" / "results" / "summary.json", "adaptive300")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9), facecolor=SURFACE)
    for ax, (title, path, integ) in zip(axes, sets):
        two = json.loads(path.read_text())["kinds"]["two"]
        ax.set_xscale("log")
        range_rows(ax, [(integ, SHORT[integ], two["integrated"]["total_first25_values"]),
                        ("lewm", SHORT["lewm"], two["lewm"]["total_first25_values"]),
                        ("fast_lewm", SHORT["fast_lewm"], two["fast_lewm"]["total_first25_values"])])
        style(ax)
        ax.set_xlim(0.15, 400)
        ax.set_xlabel("seconds over the first 25 steps (log scale)", fontsize=9, color=MUTED)
        ax.set_title(f"Tasks from the {title}: {two['tasks']} tasks", fontsize=9.5, color=INK, loc="left")
    fig.suptitle("Two-cube replay: total controller computation over the first 25 steps (goals generated by the adaptive reasoning system)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.06, "Mark: p50; line: p5 to p95. Fast LeWM: the 47 tasks run on 2026-11-24 planned in 0.37 s per call against 0.57 s for the "
             "tasks of 2026-11-23 (machine state), so its times mix both.", fontsize=8, color=MUTED, ha="left")
    fig.tight_layout()
    save(fig, "cem300_replay_cost.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    success_fig()
    handover_fig()
    replay_fig()
    rec = step_records()
    step_time_fig(rec)
    planning_fig(rec)
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
