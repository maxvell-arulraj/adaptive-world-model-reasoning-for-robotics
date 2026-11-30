"""The rule margin of test 13, applied on top of test 12 (wording `two_options`: step options 0.5 and 2 cm).

Problem found in test 12: the rules call the gripper "high" from 10 cm, and the lift aims at exactly 10 cm. The lift
therefore ends on the line; each sideways move with the cube held lowers the arm by about 0.1 cm, the rules see "not
high" again and ask for a new lift. The label flips between "lift the cube" and "move above the target" on a 0.1 cm
sag, which wastes steps and puts noise into the labels that train the confidence network.

The fix keeps the line and moves the arm away from it:

* part 1, ``lift``: the lift aims at 12 cm (``LIFT_TARGET_CM``) instead of 10 cm. "High" still starts at 10 cm: it is
  the height state of the perception (``gripper_height_low`` = 0.10 m), which this change does not touch. Below 10 cm
  the distance asked is therefore always 2 cm or more, so the expected lift step is always 2 cm;
* part 2, ``hold``: while the gripper holds the cube and the next action is "move above the target", the code sets
  the up/down number of the OGBench action to a correction toward 12 cm (``CARRY_HEIGHT_CM``), in place of 0. The
  router is not asked about it and is not scored on it, like the gripper command that the code also adds; the rule
  policy gets the same correction.

``apply_rule_margin`` installs test 12 (``two_options``), then the chosen parts, in the running process only; the
source files of tests 8, 9, 11 and 12 are not edited.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "12.test_step_wording"))
import question_wording as qw  # noqa: E402  (test 12, which installs test 11 and the paths of tests 8 and 9)

WORDING = "two_options"
PARTS = ("lift", "hold", "both")
PART_FOLDERS = {p: f"margin-{p}" for p in PARTS}
HIGH_CM = 10            # "high" from here: the perception height state, unchanged
LIFT_TARGET_CM = 12     # part 1: where the lift aims
CARRY_HEIGHT_CM = 12    # part 2: the height held during the carry

_gripper = {"z_cm": None}   # gripper height of the step being decided, set when the router view is built
_counts = {"hold_steps": 0}


def apply_rule_margin(parts: str, two_cubes: bool = False) -> None:
    """Install test 12 (two_options) and the margin parts in the modules of tests 8 and 9 (this process only)."""
    assert parts in PARTS, parts
    qw.apply_wording(WORDING, two_cubes=two_cubes)
    import closed_loop as cl
    import extract_episode as ee

    assert ee.HIGH_CM == HIGH_CM, ee.HIGH_CM
    if parts in ("lift", "both"):
        ee.HIGH_CM = LIFT_TARGET_CM   # read only by the lift distance, max(HIGH_CM - gz, 1); "high" itself is the perception state
    hold = parts in ("hold", "both")

    base_view = cl.router_view

    def router_view(state: dict, wording: str = "tuned"):
        _gripper["z_cm"] = 100 * state["gripper"]["position_xyz"][2]
        return base_view(state, wording)

    cl.router_view = router_view
    modules = [cl]
    if two_cubes:
        import stack_two_cubes as st

        base_view_2 = st.router_view_2

        def router_view_2(fingers, k, rec, other, place):
            _gripper["z_cm"] = 100 * rec["gripper"]["position_xyz"][2]
            return base_view_2(fingers, k, rec, other, place)

        st.router_view_2 = router_view_2
        modules.append(st)
    for m in modules:
        base_action = m.to_action

        def to_action(next_action: str, move: dict | None, fingers: str, cm_per_unit: float, _base=base_action) -> list[float]:
            a = _base(next_action, move, fingers, cm_per_unit)
            if hold and next_action == "move above the target" and fingers == "holding" and _gripper["z_cm"] is not None:
                a[2] = round(max(-1.0, min(1.0, (CARRY_HEIGHT_CM - _gripper["z_cm"]) / cm_per_unit)), 4)
                _counts["hold_steps"] += 1
            return a

        m.to_action = to_action


def margin_record(parts: str) -> dict:
    """What the run JSON stores about the margin (its own "high_cm" field still reads 10: the height of "high")."""
    return {"parts": parts, "high_from_cm": HIGH_CM,
            "lift_target_cm": LIFT_TARGET_CM if parts in ("lift", "both") else HIGH_CM,
            "carry_height_cm": CARRY_HEIGHT_CM if parts in ("hold", "both") else None,
            "hold_steps": _counts["hold_steps"]}


def tag_latest_run(out_dir: Path, parts: str) -> Path | None:
    """Add the wording record of test 12 and the margin record to the newest run JSON under out_dir."""
    runs = sorted(p for p in out_dir.glob("*/*.json") if not p.name.endswith("_replay.json"))
    if not runs:
        return None
    path = max(runs, key=lambda p: p.parent.name)
    data = json.loads(path.read_text())
    data["question_wording"] = qw.wording_record(WORDING)
    data["rule_margin"] = margin_record(parts)
    path.write_text(json.dumps(data, indent=1))
    return path
