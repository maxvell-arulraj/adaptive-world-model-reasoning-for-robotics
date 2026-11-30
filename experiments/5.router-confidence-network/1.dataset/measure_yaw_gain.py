"""Measure the yaw gain of the arm from the expert episodes.

The OGBench action carries a yaw component dyaw in [-1, 1]. The geometric yaw target of the confidence
network is clip(yaw_rel_sym / gain, -1, 1), where yaw_rel_sym is the cube's yaw seen from the gripper,
wrapped to (-45, 45] degrees because of the cube's four-fold symmetry, and gain is the change of that offset
realized by one step at a command of 1. This script fits the gain from the recorded expert steps: in-scope
steps with open fingers and a deliberate yaw command (|dyaw| >= 0.15), paired with the next step.

Run from anywhere with the standard library only:
    python3 1.dataset/measure_yaw_gain.py
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S8 = ROOT / "experiments/2.system-1-model-router-openjev/tests/8.test_episode_replay"
REC = Path(__file__).resolve().parent / "records"
DEADBAND = 0.15      # |dyaw| below this is noise (same deadband as the expert gripper channel in stage 8)
WRAP_JUMP_DEG = 30   # a change larger than this between two steps is a wrap of the symmetric angle, not a turn


def files() -> list[Path]:
    out = [S8 / "episode-42_steps.json"] + sorted((S8 / "holdout").glob("episode-*_steps.json"))
    out += sorted(Path(p) for p in glob.glob(str(REC / "episode-*_steps.json")))
    return out


def main() -> None:
    xs, ys, pairs = [], [], 0
    sat_sign_ok = sat_n = 0
    for f in files():
        recs = [r for r in json.loads(f.read_text())["records"] if r["in_scope"]]
        for a, b in zip(recs, recs[1:]):
            dyaw = a["expert"]["values"][3]
            delta = b["yaw_rel_sym_deg"] - a["yaw_rel_sym_deg"]
            if a["fingers"] != "open" or abs(dyaw) < DEADBAND or abs(delta) > WRAP_JUMP_DEG:
                continue
            xs.append(dyaw)
            ys.append(delta)
            pairs += 1
            if abs(dyaw) >= 0.5:
                sat_n += 1
                sat_sign_ok += (dyaw > 0) == (a["yaw_rel_sym_deg"] > 0)
    gain = -sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)   # delta ~ -gain * dyaw
    ratios = [-y / x for x, y in zip(xs, ys)]
    print(f"files {len(files())}, pairs used {pairs}")
    print(f"least-squares gain {gain:.2f} deg per unit per step (delta_offset = -gain * dyaw); median ratio {statistics.median(ratios):.2f}")
    print(f"sign convention check on saturated commands: dyaw has the sign of yaw_rel_sym on {sat_sign_ok} / {sat_n}")
    # agreement of the geometric target with the expert command on the same steps
    err, sign_ok, n = [], 0, 0
    for f in files():
        for r in json.loads(f.read_text())["records"]:
            if not r["in_scope"] or r["fingers"] != "open":
                continue
            dyaw = r["expert"]["values"][3]
            target = max(-1.0, min(1.0, r["yaw_rel_sym_deg"] / gain))
            err.append(abs(target - dyaw))
            if abs(dyaw) >= 0.5:
                n += 1
                sign_ok += (target > 0) == (dyaw > 0)
    print(f"open-finger steps {len(err)}: mean |target - expert dyaw| {statistics.mean(err):.3f}, median {statistics.median(err):.3f}; "
          f"sign agreement on saturated expert turns {sign_ok} / {n}")


if __name__ == "__main__":
    main()
