#!/usr/bin/env python3
"""Paired comparison of System 1 alone (shadow runs) and the adaptive system on the same scenes (standard library only).

A pair = a shadow run and an adaptive run with the same episodes, disturbance plan, severity and seed. Until the first
applied rejection the two runs execute the same actions (the gate never changes an action in shadow mode, and the
disturbance draws come from the same seeded generator), so every difference in outcome comes from the hand-overs.

Per pair: whether the disturbance happened, outcome of both (stop reason, last step, stable success), the adaptive
hand-overs (world-model plans and steps, rejections overridden by the bounded hand-over), grasp attempts of both. Then
the totals: stable successes per mode, pairs with at least one hand-over, and among them the outcome changes (adaptive
better: success where System 1 failed, or fewer steps; worse: the opposite; same).

    python3 compare_pairs.py runs/batch_v2            # prints the tables and writes runs/batch_v2/pairs.md
    python3 compare_pairs.py runs/batch_v2_cem900 --shadow-from runs/batch_v2
                                                      # adaptive runs of one folder against the shadow runs of another
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def key(s: dict) -> tuple:
    sp = s["spec"]
    return (tuple(sp["episodes"]), tuple(sp["plan"]), sp["severity"], sp["seed"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder of the adaptive runs (and of the shadow runs unless --shadow-from)")
    parser.add_argument("--shadow-from", type=Path, default=None, help="folder that holds the shadow runs")
    args = parser.parse_args()
    runs = defaultdict(dict)
    for folder, modes in ((args.shadow_from, ("shadow",)), (args.folder, ("shadow", "adaptive") if args.shadow_from is None else ("adaptive",))):
        if folder is None:
            continue
        for f in sorted(folder.glob("*/summary.json")):
            s = json.loads(f.read_text())
            if s["mode"] in modes:
                runs[key(s)][s["mode"]] = s
    lines = ["| Scene | Disturbance happened | System 1 alone | Adaptive | Hand-overs (plans, world-model steps, overridden) | Grasp attempts System 1 / adaptive | Change |",
             "|---|---|---|---|---|---|---|"]
    tot = {"pairs": 0, "s1_success": 0, "ad_success": 0, "with_hand_over": 0, "better": 0, "worse": 0, "same": 0, "rescued": 0, "broken": 0,
           "extra_steps": []}
    for k in sorted(runs):
        pair = runs[k]
        if "shadow" not in pair or "adaptive" not in pair:
            continue
        a, b = pair["shadow"], pair["adaptive"]
        tot["pairs"] += 1
        tot["s1_success"] += int(a["stable_success"])
        tot["ad_success"] += int(b["stable_success"])
        w = b.get("world_model") or {}
        plans = w.get("plans", 0)
        happened = bool(a["injections_actual"])
        change = "same"
        if plans:
            tot["with_hand_over"] += 1
            if b["stable_success"] and not a["stable_success"]:
                change, tot["rescued"] = "better (rescued)", tot["rescued"] + 1
            elif a["stable_success"] and not b["stable_success"]:
                change, tot["broken"] = "worse (lost the task)", tot["broken"] + 1
            elif b["stable_success"] and a["stable_success"]:
                d = b["steps"] - a["steps"]
                tot["extra_steps"].append(d)
                change = "same steps" if d == 0 else (f"slower (+{d} steps)" if d > 0 else f"faster ({d} steps)")
            else:
                change = "both failed"
            tot["better" if change.startswith(("better", "faster")) else "worse" if change.startswith(("worse", "slower")) else "same"] += 1
        else:
            tot["same"] += int(a["steps"] == b["steps"] and a["stable_success"] == b["stable_success"])
        out = lambda s: f"{s['stop_reason']} at {s['steps']}, {'stable' if s['stable_success'] else 'not stable'}"  # noqa: E731
        ep = "-".join(str(e) for e in k[0])
        lines.append(f"| {ep} {'+'.join(k[1]) or 'clean'} | {'yes' if happened else 'no'} | {out(a)} | {out(b)} | "
                     f"{plans}, {w.get('executed_steps', 0)}, {(b.get('gate') or {}).get('rejections_overridden', 0)} | "
                     f"{a['grasp_attempts']} / {b['grasp_attempts']} | {change} |")
    ex = tot["extra_steps"]
    summary = [f"Pairs: {tot['pairs']}. Stable successes: System 1 alone {tot['s1_success']}, adaptive {tot['ad_success']}.",
               f"Pairs with at least one hand-over to the world model: {tot['with_hand_over']} (better {tot['better']}, worse {tot['worse']}, "
               f"other {tot['with_hand_over'] - tot['better'] - tot['worse']}); rescued (adaptive stable, System 1 not) {tot['rescued']}; "
               f"lost (System 1 stable, adaptive not) {tot['broken']}.",
               (f"Both stable with a hand-over: {len(ex)} pairs, extra steps of the adaptive run mean {sum(ex) / len(ex):+.1f}, "
                f"min {min(ex):+d}, max {max(ex):+d}." if ex else "No pair with a hand-over where both are stable.")]
    text = "\n".join(lines) + "\n\n" + "\n".join(summary) + "\n"
    (args.folder / "pairs.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
