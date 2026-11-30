#!/usr/bin/env python3
"""Regression check against the reference loop: a run of this folder versus a stored run of test 14 on the same scene.

With the gate in ``shadow`` mode (or with no gate, ``router_only``) the loop of the adaptive reasoning system must execute exactly what the
test 14 loop (``rollout_loop.run_rollout``) executed: same router choices and probabilities, same movement answers, same
executed actions, same visited states, same stop reason. The check compares, state by state, the router's next-action
choice and probability, the decoded move, the executed action and its source, the gripper and cube positions (to 1e-6
m), and the summary (stop reason, steps, stable success, grasp attempts).

Standard library only:

    python3 tests/compare_reference.py runs/<run>/<run>.json ../experiments/2.system-1-model-router-openjev/tests/14.test_intervention_network/1.classic_episode_setup/runs/<run>/<run>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def live(states: list[dict]) -> list[dict]:
    return [s for s in states if not s.get("settle")]


def main() -> int:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    sa, sb = live(a["states"]), live(b["states"])
    issues = []
    if len(sa) != len(sb):
        issues.append(f"live states {len(sa)} vs {len(sb)}")
    worst_pos = 0.0
    for i, (x, y) in enumerate(zip(sa, sb)):
        rx, ry = x["router"], y["router"]
        na_x, na_y = rx.get("next_action"), ry.get("next_action")
        if (na_x is None) != (na_y is None) or (na_x and (na_x["choice"] != na_y["choice"] or abs(na_x["p"] - na_y["p"]) > 1e-4)):
            issues.append(f"state {i}: router answer {na_x and (na_x['choice'], na_x['p'])} vs {na_y and (na_y['choice'], na_y['p'])}")
        if rx.get("move") != ry.get("move"):
            issues.append(f"state {i}: move {rx.get('move')} vs {ry.get('move')}")
        ax, ay = x.get("action"), y.get("action")
        if (ax is None) != (ay is None) or (ax and (ax["values"] != ay["values"] or ax["source"] != ay["source"])):
            issues.append(f"state {i}: action {ax and (ax['values'], ax['source'])} vs {ay and (ay['values'], ay['source'])}")
        for key in ("gripper", "cube"):
            d = max(abs(u - v) for u, v in zip(x[key]["position_xyz"], y[key]["position_xyz"]))
            worst_pos = max(worst_pos, d)
            if d > 1e-6:
                issues.append(f"state {i}: {key} position differs by {d:.2e} m")
    for k in ("stop_reason", "steps", "stable_success", "grasp_attempts"):
        if a["summary"][k] != b["summary"][k]:
            issues.append(f"summary {k}: {a['summary'][k]} vs {b['summary'][k]}")
    print(f"compared {min(len(sa), len(sb))} live states; largest position difference {worst_pos:.2e} m; "
          f"summary {a['summary']['stop_reason']} at step {a['summary']['steps']} vs {b['summary']['stop_reason']} at step {b['summary']['steps']}")
    for line in issues[:30]:
        print("DIFF", line)
    print("RESULT", "IDENTICAL" if not issues else f"DIFFERENT ({len(issues)} differences)")
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
