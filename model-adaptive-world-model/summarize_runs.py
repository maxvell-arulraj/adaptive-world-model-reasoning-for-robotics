#!/usr/bin/env python3
"""One markdown table of the runs in ``runs/`` (or the folders given), from their ``summary.json`` (standard library only).

Columns: scene and disturbance, mode, gate scope and threshold, outcome (stop reason, last step, stable success),
executed steps per branch (System 1, world model, injection), gate counts (judged, inside the scope, at or above the
threshold, rejected and handed to the world model or, in shadow mode, rejections that would have happened), world-model
plans (number, mean planning time, blocks that ended closer to their goal in latent space), wall time.

    python3 summarize_runs.py                 # every run, written to runs/summary.md and printed
    python3 summarize_runs.py --tag offcentre # runs whose folder name contains the text
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(run: Path) -> str | None:
    f = run / "summary.json"
    if not f.exists():
        return None
    s = json.loads(f.read_text())
    cfg = (s.get("extra") or {}).get("config", {})
    spec = s["spec"]
    b, g, w = s["branches"], s.get("gate") or {}, s.get("world_model") or {}
    scene = "-".join(str(e) for e in spec["episodes"]) + (f" {'+'.join(spec['plan'])} ({spec['severity']}, seed {spec['seed']})" if spec["plan"] else " clean")
    gate_txt = "-" if not g else f"{g['judged']} / {g['in_scope_steps']} / {g['above_threshold']} / " + (
        str(g["rejected_applied"]) if s["mode"] == "adaptive" else f"({g['would_reject_in_shadow']})")
    thr = "-" if s["mode"] == "router_only" else f"{cfg.get('gate_scope', '?')}, {cfg.get('threshold') if cfg.get('threshold') is not None else 'cal.'}"
    wm_set = "-" if s["mode"] != "adaptive" else f"{cfg.get('wm_action_box', 'none')}, {cfg.get('max_plans_in_row', 0) or 'unbounded'}/{cfg.get('cooldown_steps', 0)}"
    wm_txt = "-" if not w else f"{w['plans']}, {w['plan_seconds_mean']:.2f} s, {w['closer_to_goal_after_block']}/{w['plans']}"
    return (f"| {run.name[:15]} | {scene} | {s['mode']} | {thr} | {wm_set} | {s['stop_reason']} at {s['steps']} | {'yes' if s['stable_success'] else 'no'} | "
            f"{b['system1']} / {b['world_model']} / {b['injection']} | {gate_txt} | {wm_txt} | {s['grasp_attempts']} | {s['wall_seconds']:.0f} s |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="run folders, or folders of run folders (default: every run under runs/)")
    parser.add_argument("--tag", default="")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "summary.md")
    args = parser.parse_args()
    roots = args.runs or [HERE / "runs"]
    runs = sorted({f.parent for r in roots for f in ([r / "summary.json"] if (r / "summary.json").exists() else r.rglob("summary.json"))})
    runs = [r for r in runs if args.tag in r.name]
    lines = ["| Run | Scene | Mode | Gate scope, threshold | CEM box, plans in a row / cooldown | Stop | Stable success | Steps System 1 / world model / injection | Gate judged / in scope / "
             "above threshold / rejected (shadow: would reject) | World-model plans, time per plan, blocks closer to the goal | Grasp attempts | Wall time |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [r for r in (row(x) for x in runs) if r]
    text = "\n".join(lines) + "\n"
    if not args.runs and not args.tag:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
