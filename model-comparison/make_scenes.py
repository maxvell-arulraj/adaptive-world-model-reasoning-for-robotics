#!/usr/bin/env python3
"""Scene list of the comparison (``scenes_v1.json``), standard library only.

* **single-cube scenes**: 60 episodes of the ``test_clean`` suite of ``model-continuous-policy-network``
  (``manifest/eval_suites_v1.json``: held out from the continuous policy's training), evenly spread over the 216 test
  episodes. 45 run clean; 15 get one disturbance of the router loop (``rollout_loop.make_plan``: ``early_close``,
  ``offcentre_close``, ``repeated_close``, 5 each, severe, seed 0), the injections of the earlier batches.
* **two-cube scenes**: 24 pairs of the ``heldout_two_cube`` suite (never trained on by any model of the study: cube 1
  goes on the target, cube 2 on top of cube 1), evenly spread over the 121 pairs.

The order interleaves the kinds (single, single, two, single, ...), so that every model runs the scenes in the same
order and a run stopped early still holds a balanced set.

    python3 make_scenes.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = HERE.parent / "model-continuous-policy-network" / "manifest" / "eval_suites_v1.json"


def spread(items: list, n: int) -> list:
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def main() -> None:
    suites = json.loads(SUITES.read_text())["suites"]
    singles = spread(sorted(suites["test_clean"], key=lambda s: s["episodes"][0]), 60)
    pairs = spread(sorted(suites["heldout_two_cube"], key=lambda s: s["episodes"]), 24)
    disturb = ["early_close", "offcentre_close", "repeated_close"]
    single_scenes = []
    for i, s in enumerate(singles):
        ep = s["episodes"][0]
        plan = [disturb[(i // 4) % 3]] if i % 4 == 3 else []          # every 4th scene: one disturbance (15 of 60)
        single_scenes.append({"id": f"s{ep:04d}" + (f"-{plan[0]}" if plan else ""), "kind": "single", "episodes": [ep], "plan": plan,
                              "severity": "severe", "seed": 0, "max_steps": 250, "source": s["id"]})
    two_scenes = [{"id": f"t{p['episodes'][0]:04d}-{p['episodes'][1]:04d}", "kind": "two", "episodes": list(p["episodes"]), "plan": [],
                   "severity": "severe", "seed": 0, "max_steps": 400, "source": p["id"]} for p in pairs]
    order, si, ti = [], 0, 0
    while si < len(single_scenes) or ti < len(two_scenes):          # 5 single scenes for every 2 two-cube scenes
        for _ in range(5):
            if si < len(single_scenes):
                order.append(single_scenes[si]); si += 1
        for _ in range(2):
            if ti < len(two_scenes):
                order.append(two_scenes[ti]); ti += 1
    out = {"name": "scenes_v1", "source": str(SUITES.relative_to(HERE.parent)),
           "counts": {"single_clean": sum(1 for s in single_scenes if not s["plan"]), "single_disturbed": sum(1 for s in single_scenes if s["plan"]),
                      "two_cube": len(two_scenes)}, "scenes": order}
    (HERE / "scenes_v1.json").write_text(json.dumps(out, indent=1))
    print(out["counts"], len(order), "scenes;", [s["id"] for s in order[:8]])


if __name__ == "__main__":
    main()
