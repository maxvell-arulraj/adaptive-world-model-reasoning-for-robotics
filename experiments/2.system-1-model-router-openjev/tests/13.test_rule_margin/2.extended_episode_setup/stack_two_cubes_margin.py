#!/usr/bin/env python3
"""Test 13, setup 2: the two-cube loop of test 12 (`two_options`) with the rule margin (see ../rule_margin.py).

Runs the main loop of tests/9.test_closed_loop/2.extended_episode_setup/stack_two_cubes.py after installing test 12
(`two_options`) and the margin parts of --parts: lift, hold or both (default). Every other option is the one of
stack_two_cubes.py (--policy, --episode, --cube2-episode, --no-images, ...).

Writes runs/margin-<parts>/<timestamp>_episodes-<a>-<b>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_margin.py --episode 42 --cube2-episode 43 --policy rules
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rule_margin as rm  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--parts", default="both", choices=list(rm.PARTS))
    args, rest = parser.parse_known_args()
    out_dir = HERE / "runs" / rm.PART_FOLDERS[args.parts]
    rest += ["--out-dir", str(out_dir)]
    rm.apply_rule_margin(args.parts, two_cubes=True)
    import stack_two_cubes

    sys.argv = [sys.argv[0], *rest]
    stack_two_cubes.main()
    print(f"rule margin {rm.margin_record(args.parts)} recorded in {rm.tag_latest_run(out_dir, args.parts)}")


if __name__ == "__main__":
    main()
