#!/usr/bin/env python3
"""Test 13, setup 1: the closed loop of test 12 (`two_options`) with the rule margin (see ../rule_margin.py).

Runs the main loop of tests/9.test_closed_loop/1.classic_episode_setup/closed_loop.py after installing test 12
(`two_options`) and the margin parts of --parts: lift (the lift aims at 12 cm), hold (the carry holds 12 cm) or both
(default). Every other option is the one of closed_loop.py (--policy, --episode, --no-images, ...).

Writes runs/margin-<parts>/<timestamp>_episode-<id>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_margin.py --episode 99 --policy rules
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rule_margin as rm  # noqa: E402

so = rm.qw.so


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--parts", default="both", choices=list(rm.PARTS))
    parser.add_argument("--episode", type=int, default=42)
    args, rest = parser.parse_known_args()
    out_dir = HERE / "runs" / rm.PART_FOLDERS[args.parts]
    rest += ["--episode", str(args.episode), "--out-dir", str(out_dir)]
    in_stage8 = args.episode == 42 or (so.STAGE8 / "holdout" / f"episode-{args.episode}_steps.json").exists()
    if not in_stage8 and "--records" not in rest:
        rest += ["--records", str(so.RECORDS_EXP5 / f"episode-{args.episode}_steps.json")]
    rm.apply_rule_margin(args.parts)
    import closed_loop

    sys.argv = [sys.argv[0], *rest]
    closed_loop.main()
    print(f"rule margin {rm.margin_record(args.parts)} recorded in {rm.tag_latest_run(out_dir, args.parts)}")


if __name__ == "__main__":
    main()
