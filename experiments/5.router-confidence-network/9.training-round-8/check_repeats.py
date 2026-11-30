#!/usr/bin/env python3
"""How many of the planned repeats fired in the runs of a manifest (dry run or router run), per family.

A repeat fired when its third stage (the disturbance) triggered after the hand-over. Reads the run files only.
For test variants, nothing is read.

    .venv/bin/python 9.training-round-8/check_repeats.py --manifest trial --dry-run
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fired(run: dict) -> tuple[int, int]:
    """(planned repeats, disturbances that fired after the hand-over). The disturbance stages are the stages after the
    setup that hold a script (their number differs between trial 1 and the gate fix of trial 2)."""
    fire_stages = {i for i, s in enumerate(run["spec"]["stages"]) if i > 0 and s.get("script")}
    n = sum(1 for e in run["summary"]["events"] if e["stage"] in fire_stages and e.get("reached"))
    return len(fire_stages), n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = HERE / ("runs_dry" if args.dry_run else "runs") / args.manifest
    st = defaultdict(lambda: defaultdict(int))
    for p in sorted(root.glob("train/*/*.json")) + sorted(root.glob("val/*/*.json")):
        run = json.loads(p.read_text())
        f = run["spec"]["family"]
        s = st[f]
        s["runs"] += 1
        if not run["summary"]["setup_valid"]:
            continue
        s["valid"] += 1
        planned, n = fired(run)
        s["planned"] += planned
        s["fired"] += n
        s["all_fired"] += int(n == planned)
        s["attempts"] += run["summary"]["grasp_attempts"]
    print(f"| Family | Runs (valid) | Repeats planned | Repeats fired | Runs with every repeat fired | Grasp attempts |")
    print("|---|---|---|---|---|---|")
    for f, s in sorted(st.items()):
        print(f"| {f} | {s['runs']} ({s['valid']}) | {s['planned']} | {s['fired']} | {s['all_fired']} | {s['attempts']} |")


if __name__ == "__main__":
    main()
