#!/usr/bin/env python3
"""Test 12, setup 2: the two-cube loop of test 11 setup 2 (options 0.5, 1, 2 cm) with the question wording of a variant.

Runs the main loop of tests/9.test_closed_loop/2.extended_episode_setup/stack_two_cubes.py after installing the options
of test 11 and the wording of --variant (see ../question_wording.py): none, step, axes or both. Every other option is
the one of stack_two_cubes.py (--policy, --episode, --cube2-episode, --no-images, ...).

Writes runs/wording-<variant>/<timestamp>_episodes-<a>-<b>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_wording.py --variant both --episode 42 --cube2-episode 43
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import question_wording as qw  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", default="both", choices=list(qw.VARIANTS))
    args, rest = parser.parse_known_args()
    out_dir = HERE / "runs" / qw.VARIANT_FOLDERS[args.variant]
    rest += ["--out-dir", str(out_dir)]
    qw.apply_wording(args.variant, two_cubes=True)
    import stack_two_cubes

    sys.argv = [sys.argv[0], *rest]
    stack_two_cubes.main()
    print(f"question wording recorded in {qw.tag_latest_run(out_dir, args.variant)}")


if __name__ == "__main__":
    main()
