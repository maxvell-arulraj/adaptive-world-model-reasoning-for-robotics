#!/usr/bin/env python3
"""Prepare fresh dataset episodes for the final-evaluation pool: perception JSON, then stage 8 records.

The loop needs, per episode, the stage 8 records (``episode-<id>_steps.json``: the in-scope cycle, finger thresholds,
phase labels) which the extraction script builds from the perception JSON of the episode. Episodes 0 to 100 were
prepared for the earlier tests and rounds; this script runs the same two scripts, with the same settings, on episodes
that nothing in the project has used so far, into ``episodes/perception/`` and ``episodes/records/`` next to it.

    MUJOCO_GL=egl <test 9 venv>/bin/python 4.training-round-3/prepare_episodes.py --episodes 101-130
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONVERTER = ROOT / "experiments/4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py"
EXTRACTOR = ROOT / "experiments/2.system-1-model-router-openjev/tests/8.test_episode_replay/extract_episode.py"
DATASET = Path(os.environ.get("STABLEWM_HOME", ROOT / "datasets" / "stablewm-data")) / "datasets" / "ogbench" / "cube_single_expert.h5"


def parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", required=True, help="e.g. 101-130 or 101,103")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out-dir", type=Path, default=HERE / "episodes")
    args = parser.parse_args()
    perception_dir, records_dir = args.out_dir / "perception", args.out_dir / "records"
    perception_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)
    for ep in parse_range(args.episodes):
        rec = records_dir / f"episode-{ep}_steps.json"
        if rec.exists():
            print(f"episode {ep}: records exist, skipped")
            continue
        subprocess.run([sys.executable, str(CONVERTER), "--dataset", str(args.dataset), "--episode-id", str(ep), "--start-step", "0",
                        "--end-step", "201", "--no-images", "--output-dir", str(perception_dir)], check=True, capture_output=True, text=True)
        js = sorted(perception_dir.glob(f"{args.dataset.stem}/*_episode-{ep}_steps-0-201/*.json"))[-1]
        subprocess.run([sys.executable, str(EXTRACTOR), "--json", str(js), "--out-dir", str(records_dir)], check=True, capture_output=True, text=True)
        n = sum(r["in_scope"] for r in json.loads(rec.read_text())["records"])
        print(f"episode {ep}: perception {js.name}, records {rec.name}, {n} steps in cycle 1")


if __name__ == "__main__":
    main()
