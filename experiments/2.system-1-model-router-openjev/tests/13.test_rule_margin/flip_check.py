"""Check the edge of "high" in runs: label flips back to "lift the cube" during the carry, and the carry height.

For each run JSON given (any test from 9 on, both setups): the steps labelled "lift the cube", the number of times the
label goes from "move above the target" back to "lift the cube" (a flip on the edge of "high"), and the lowest and
highest gripper height while the label is "move above the target".

    python3 flip_check.py <run>.json [<run>.json ...]        (standard library only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LIFT, CARRY = "lift the cube", "move above the target"


def check(path: Path) -> dict:
    run = json.loads(path.read_text())
    states = [e for e in run["states"] if "action" in e]
    phases = [e["router"]["phase"] for e in states]
    carry_z = [100 * e["gripper"]["position_xyz"][2] for e, p in zip(states, phases) if p == CARRY]
    return {"run": path.parent.name, "steps": run["summary"]["steps"], "outcome": run["summary"].get("stop_reason"),
            "lift_steps": phases.count(LIFT),
            "flips_back_to_lift": sum(a == CARRY and b == LIFT for a, b in zip(phases, phases[1:])),
            "carry_height_cm": (round(min(carry_z), 2), round(max(carry_z), 2)) if carry_z else None}


def main() -> None:
    print("| Run | Outcome | Steps | Lift steps | Flips carry -> lift | Carry height, cm (min to max) |\n|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        c = check(Path(arg))
        h = "-" if c["carry_height_cm"] is None else f"{c['carry_height_cm'][0]} to {c['carry_height_cm'][1]}"
        print(f"| {c['run']} | {c['outcome']} | {c['steps']} | {c['lift_steps']} | {c['flips_back_to_lift']} | {h} |")


if __name__ == "__main__":
    main()
