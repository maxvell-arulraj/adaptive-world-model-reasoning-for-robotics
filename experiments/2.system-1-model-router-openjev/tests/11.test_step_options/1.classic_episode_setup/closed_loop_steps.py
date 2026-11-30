#!/usr/bin/env python3
"""Test 11, setup 1: the closed loop of test 9 setup 1 with the step options 0.5, 1 and 2 cm.

Runs the main loop of tests/9.test_closed_loop/1.classic_episode_setup/closed_loop.py after installing the chosen
ladder (see ../step_options.py). --ladder stage9 runs the same loop with the options of test 9, as the paired
baseline. Every other option is the one of closed_loop.py (--policy, --episode, --no-images, ...).

Writes runs/ladder-<options>/<timestamp>_episode-<id>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_steps.py --policy openjev --episode 42 --ladder new
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import step_options as so  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ladder", default="new", choices=list(so.LADDERS))
    parser.add_argument("--episode", type=int, default=42)
    args, rest = parser.parse_known_args()
    rest += ["--episode", str(args.episode), "--out-dir", str(HERE / "runs" / so.LADDER_FOLDERS[args.ladder])]
    in_stage8 = args.episode == 42 or (so.STAGE8 / "holdout" / f"episode-{args.episode}_steps.json").exists()
    if not in_stage8 and "--records" not in rest:
        rest += ["--records", str(so.RECORDS_EXP5 / f"episode-{args.episode}_steps.json")]
    if args.ladder == "new":
        so.apply_new_ladder()
    import closed_loop

    sys.argv = [sys.argv[0], *rest]
    closed_loop.main()


if __name__ == "__main__":
    main()
