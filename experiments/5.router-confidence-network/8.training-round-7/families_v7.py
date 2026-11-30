"""The grasp setups of round 7: eight families of round 5, unchanged, and three new ones.

A family is a function ``(level, rng) -> (stages, params)`` read by ``variant_loop.run_variant`` of round 5 (imported,
not edited): ``level`` 1 to 3 is the strength (mild, moderate, severe), ``rng`` draws the free parameters (direction,
side, timing). Every setup ends by handing the scene to the router at or right after a grasp; nothing here decides an
outcome: the router may recover (a retry that works) or fail again.

| Kind of bad grasp | Family | Origin |
|---|---|---|
| cube at the edge of the finger pads (slips when lifted) | ``pad_edge_grasp`` | round 5 |
| gripper twisted against the cube | ``corner_grasp`` | round 5 |
| edge offset and twist together, router from the hold on | ``edge_twist_grasp`` | new |
| fingers close too high on the cube | ``high_grasp`` | new (stronger ``weak_grasp_lift`` of round 5) |
| cube shifted along the pads just after the fingers start closing | ``nudge_at_close`` | new |
| fingers close too early, above the cube | ``early_close`` | round 5 |
| off-centre close in any direction | ``offcentre_close`` | round 5 |
| pad-edge grasp on the second cube (stacking scene) | ``pad_edge_grasp_stack`` | round 5 |
| twisted grasp on the second cube (stacking scene) | ``corner_grasp_stack`` | round 5 |
| re-grasp of a cube that fell from the stack | ``stack_release_offset`` | round 5 |
| re-grasp of a cube dropped during the carry | ``drop_during_carry`` | round 5 |

Distances in cm, angles in degrees; 0 and 180 degrees from the gripper yaw are the directions along the finger pads
(90 and 270 are the closing axis, along which the fingers re-centre the cube).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "6.training-round-5"))
import families as f5  # noqa: E402

CLOSE = f5.CLOSE


def edge_twist_grasp(level, rng):
    """Twist first, then the cube at the pad edge, then a close until the hold: the router lifts a weak grasp."""
    yaw_deg, r, axis = [5, 15, 22, 28][level], [0.5, 0.9, 1.2, 1.4][level], f5.pick(rng, [0, 180])
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]},
               "script": [{"op": "yaw_to", "target_deg": yaw_deg},
                          {"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": axis, "angle_ref": "gripper_yaw", "tol_cm": 0.15},
                          {"op": "close", "steps": 8, "until_hold": True}]}]
    return stages, {"yaw_misalignment_deg": yaw_deg, "offset_cm": r, "angle_from_gripper_yaw_deg": axis}


def high_grasp(level, rng):
    """The gripper raised before the close, so the fingers meet the upper part of the cube (round 5: up to 1.4 cm)."""
    up, r, a = [0.0, 0.9, 1.3, 1.7][level], [0.2, 0.4, 0.6, 0.8][level], f5.angle(rng)
    script = [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}]
    if up:
        script.append({"op": "move", "action": [0, 0, up / 2.1], "steps": 1})
    script.append({"op": "close", "steps": 8, "until_hold": True})
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"grasp_height_offset_cm": up, "offset_cm": r, "angle_deg": a}


def nudge_at_close(level, rng):
    """The fingers start closing, then the cube is shifted along the pads: the router takes over a close that misses."""
    shift, closes = [0.0, 0.8, 1.3, 1.8][level], [1, 1, 2, 2][level]
    axis, spread = f5.pick(rng, [0, 180]), round(float(rng.uniform(-30, 30)), 1)
    script = [{"op": "close", "steps": closes}]
    if shift:
        script.append({"op": "nudge", "r_cm": shift, "angle_deg": axis + spread, "angle_ref": "gripper_yaw"})
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"shift_cm": shift, "close_steps_before": closes, "angle_from_gripper_yaw_deg": round(axis + spread, 1)}


# name: (builder, scene kind, yaw option or None for the manifest's draw, kind of bad grasp)
FAMILIES = {
    "pad_edge_grasp": (f5.pad_edge_grasp, "single", "none", "cube at the edge of the finger pads"),
    "corner_grasp": (f5.corner_grasp, "single", "none", "gripper twisted against the cube"),
    "edge_twist_grasp": (edge_twist_grasp, "single", "none", "edge offset and twist together"),
    "high_grasp": (high_grasp, "single", None, "fingers close too high on the cube"),
    "nudge_at_close": (nudge_at_close, "single", None, "cube shifted just after the close starts"),
    "early_close": (f5.early_close, "single", None, "fingers close too early, above the cube"),
    "offcentre_close": (f5.offcentre_close, "single", None, "off-centre close in any direction"),
    "pad_edge_grasp_stack": (f5.on_cube_2(f5.pad_edge_grasp), "two", "none", "pad-edge grasp on the second cube"),
    "corner_grasp_stack": (f5.on_cube_2(f5.corner_grasp), "two", "none", "twisted grasp on the second cube"),
    "stack_release_offset": (f5.stack_release_offset, "two", None, "re-grasp of a cube that fell from the stack"),
    "drop_during_carry": (f5.drop_during_carry, "single", None, "re-grasp of a cube dropped during the carry"),
}
LEVELS = f5.LEVELS


def build(name: str, level: int, seed: int) -> tuple[list, dict]:
    builder = FAMILIES[name][0]
    return builder(level, np.random.default_rng(seed))
