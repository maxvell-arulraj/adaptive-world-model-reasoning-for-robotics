#!/usr/bin/env python3
"""Test 12, setup 1: the closed loop of test 11 setup 1 (options 0.5, 1, 2 cm) with the question wording of a variant.

Runs the main loop of tests/9.test_closed_loop/1.classic_episode_setup/closed_loop.py after installing the options of
test 11 and the wording of --variant (see ../question_wording.py): none, step, axes or both. Every other option is the
one of closed_loop.py (--policy, --episode, --no-images, ...).

Writes runs/wording-<variant>/<timestamp>_episode-<id>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_wording.py --variant both --episode 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import question_wording as qw  # noqa: E402

so = qw.so


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", default="both", choices=list(qw.VARIANTS))
    parser.add_argument("--episode", type=int, default=42)
    args, rest = parser.parse_known_args()
    out_dir = HERE / "runs" / qw.VARIANT_FOLDERS[args.variant]
    rest += ["--episode", str(args.episode), "--out-dir", str(out_dir)]
    in_stage8 = args.episode == 42 or (so.STAGE8 / "holdout" / f"episode-{args.episode}_steps.json").exists()
    if not in_stage8 and "--records" not in rest:
        rest += ["--records", str(so.RECORDS_EXP5 / f"episode-{args.episode}_steps.json")]
    qw.apply_wording(args.variant)
    import closed_loop

    sys.argv = [sys.argv[0], *rest]
    closed_loop.main()
    print(f"question wording recorded in {qw.tag_latest_run(out_dir, args.variant)}")


if __name__ == "__main__":
    main()
