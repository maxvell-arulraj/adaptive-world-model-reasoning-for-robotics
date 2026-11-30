#!/usr/bin/env python3
"""Test 11, setup 2: the two-cube loop of test 9 setup 2 with the step options 0.5, 1 and 2 cm.

Runs the main loop of tests/9.test_closed_loop/2.extended_episode_setup/stack_two_cubes.py after installing the
chosen ladder (see ../step_options.py). --ladder stage9 runs the same loop with the options of test 9, as the paired
baseline. Every other option is the one of stack_two_cubes.py (--policy, --episode, --cube2-episode, --no-images, ...).

Writes runs/ladder-<options>/<timestamp>_episodes-<a>-<b>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_steps.py --policy openjev --episode 42 --cube2-episode 43 --ladder new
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
    args, rest = parser.parse_known_args()
    rest += ["--out-dir", str(HERE / "runs" / so.LADDER_FOLDERS[args.ladder])]
    if args.ladder == "new":
        so.apply_new_ladder(two_cubes=True)
    import stack_two_cubes

    sys.argv = [sys.argv[0], *rest]
    stack_two_cubes.main()


if __name__ == "__main__":
    main()
