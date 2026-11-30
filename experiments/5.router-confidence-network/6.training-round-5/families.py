"""The mechanism families of round 5: how each difficult condition is recreated, and which parameters a variant changes.

A family is a function ``(level, rng) -> (stages, params)``: ``level`` is the position on the severity ladder
(0 nominal: the same hand-over point without the disturbance, 1 mild, 2 moderate, 3 severe) and ``rng`` draws the
free parameters (directions, timing). ``stages`` is the description read by ``variant_loop.run_variant``; ``params`` is
the flat record of what was changed, stored with the variant.

Each family names its category (the phase its condition is built in), its origin (``sourced``: built around mined
events of the round 3 rollouts, selected by ``source``; ``designed``: built around an identified mechanism without a
mined event behind it), the scene kind and, where needed, the yaw option. Distances are in cm, angles in degrees.

Nothing here decides an outcome: a nominal variant may fail and a severe one may succeed.
"""
from __future__ import annotations

import numpy as np

LEVELS = ["nominal", "mild", "moderate", "severe"]
APPROACH, ABOVE, CLOSE = "move above the cube", "lower the gripper onto the cube", "close the gripper on the cube"
LIFT, CARRY, PLACE, RELEASE = "lift the cube", "move above the target", "lower the cube onto the target", "release the cube"


def angle(rng: np.random.Generator) -> float:
    return round(float(rng.uniform(0, 360)), 1)


def pick(rng: np.random.Generator, values: list):
    return values[int(rng.integers(len(values)))]


# --- approaching ------------------------------------------------------------------------------
def low_sideways_approach(level, rng):
    r, h, a = [7, 6, 4.5, 3.5][level], [9, 3.5, 2.8, 2.5][level], angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [APPROACH], "fingers": ["open"], "cube_xy_below": 14},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "angle_ref": "approach", "height_cm": h, "z_after_xy": True,
                           "max_steps": 45}]}]
    return stages, {"distance_cm": r, "height_cm": h, "angle_deg": a}


def cube_moves_during_approach(level, rng):
    shift, reps = [0, 1.5, 3, 4][level], [1, 1, 2, 3][level]
    first, a = pick(rng, [15, 10, 6]), angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [APPROACH], "cube_xy_below": first},
               "script": [{"op": "nudge", "r_cm": shift, "angle_deg": a, "angle_ref": "approach"}] if shift else []}]
    for k in range(1, reps):
        stages.append({"driver": "router", "until": {"phase": [APPROACH, ABOVE], "cube_xy_below": 3.0, "after_steps": 2},
                       "script": [{"op": "nudge", "r_cm": shift, "angle_deg": angle(rng), "angle_ref": "world"}]})
    return stages, {"shift_cm": shift, "repetitions": reps if shift else 0, "first_at_cm": first, "angle_deg": a}


def start_positions(level, rng):
    r, h, a = [20, 15, 10, 25][level], [20, 6, 3.5, 3.5][level], angle(rng)
    stages = [{"driver": "rules", "until": {},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "angle_ref": "world", "height_cm": h, "z_after_xy": True,
                           "max_steps": 60}]}]
    return stages, {"distance_cm": r, "height_cm": h, "angle_deg": a}


# --- above-cube positioning -------------------------------------------------------------------
def band_edge_descent(level, rng):
    r, top, a = [0.5, 1.5, 1.9, 2.4][level], pick(rng, [10, 7, 5]), angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [ABOVE], "fingers": ["open"], "gz_below": top},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "height_below_cm": top, "angle_deg": a}


def early_close(level, rng):
    gap, push, closes, a = [1.2, 2.2, 3.0, 4.0][level], [0, 0.3, 0.5, 0.75][level], [0, 4, 5, 6][level], angle(rng)
    script = ([{"op": "push", "magnitude": push, "angle_deg": a, "steps": 1}] if push else []) + ([{"op": "close", "steps": closes}] if closes else [])
    stages = [{"driver": "rules", "until": {"phase": [ABOVE, CLOSE], "fingers": ["open"], "cube_gap_below": gap + 0.6}, "script": script}]
    return stages, {"gap_cm": gap, "push": push, "close_steps": closes, "angle_deg": a}


def shift_during_descent(level, rng):
    shift, gap, a = [0, 1.0, 2.0, 3.0][level], pick(rng, [6, 4, 3]), angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [ABOVE], "fingers": ["open"], "cube_gap_below": gap},
               "script": [{"op": "nudge", "r_cm": shift, "angle_deg": a, "angle_ref": "world"}] if shift else []}]
    return stages, {"shift_cm": shift, "gap_cm": gap, "angle_deg": a}


# --- grasping ---------------------------------------------------------------------------------
def offcentre_close(level, rng):
    r, closes, a = [0.3, 0.9, 1.5, 2.2][level], pick(rng, [0, 0, 3]), angle(rng)
    script = [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}] + ([{"op": "close", "steps": closes}] if closes else [])
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"offset_cm": r, "scripted_close_steps": closes, "angle_deg": a}


def wedged_close(level, rng):
    turns, r, a, d = [0, 4, 8, 12][level], [0.2, 0.4, 0.6, 0.8][level], angle(rng), pick(rng, [-1, 1])
    script = ([{"op": "yaw", "steps": turns, "direction": d}] if turns else []) + [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}]
    stages = [{"driver": "rules", "until": {"phase": [ABOVE, CLOSE], "fingers": ["open"], "gz_below": 6}, "script": script}]
    return stages, {"yaw_steps": turns * d, "offset_cm": r, "angle_deg": a}


def repeated_closes(level, rng):
    cycles, push, a = [0, 1, 2, 3][level], [0, 0.3, 0.5, 0.75][level], angle(rng)
    script = [{"op": "push", "magnitude": push, "angle_deg": a, "steps": 1}] if push else []
    for _ in range(cycles):
        script += [{"op": "close", "steps": 4}, {"op": "open", "steps": 3}]
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"cycles": cycles, "push": push, "angle_deg": a}


# --- lifting ----------------------------------------------------------------------------------
def weak_grasp_lift(level, rng):
    r, up, a = [0.3, 1.0, 1.5, 2.0][level], [0, 0.6, 1.0, 1.4][level], angle(rng)
    script = [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}]
    if up:
        script.append({"op": "move", "action": [0, 0, up / 2.1], "steps": 1})
    script.append({"op": "close", "steps": 8, "until_hold": True})
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"offset_cm": r, "grasp_height_offset_cm": up, "angle_deg": a}


def loosened_grip_lift(level, rng):
    opens, h = [0, 1, 2, 3][level], pick(rng, [4, 6, 9])
    stages = [{"driver": "rules", "until": {"phase": [LIFT, CARRY], "fingers": ["holding"], "gz_above": h},
               "script": [{"op": "open", "steps": opens}] if opens else []}]
    return stages, {"open_steps": opens, "height_above_cm": h}


# --- carrying ---------------------------------------------------------------------------------
def offcentre_grasp_carry(level, rng):
    r, a = [0.4, 1.2, 1.7, 2.2][level], angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}, {"op": "close", "steps": 8, "until_hold": True}]},
              {"driver": "rules", "until": {"phase": [CARRY], "fingers": ["holding"]}, "script": []}]
    return stages, {"offset_cm": r, "angle_deg": a}


def drop_during_carry(level, rng):
    opens, at = [0, 2, 3, 4][level], pick(rng, [25, 15, 8, 4])
    stages = [{"driver": "rules", "until": {"phase": [CARRY, PLACE], "fingers": ["holding"], "target_xy_below": at},
               "script": [{"op": "open", "steps": opens}] if opens else []}]
    return stages, {"open_steps": opens, "distance_to_target_cm": at}


def carry_height_edge(level, rng):
    h, at = [12, 10.6, 9.8, 9.0][level], pick(rng, [20, 12, 6])
    stages = [{"driver": "rules", "until": {"phase": [CARRY], "fingers": ["holding"], "target_xy_below": at},
               "script": [{"op": "servo", "ref": "target", "r_cm": at - 1, "angle_deg": 0, "angle_ref": "approach", "height_cm": h, "tol_cm": 1.5, "max_steps": 8}]}]
    return stages, {"height_cm": h, "distance_to_target_cm": at}


def carry_overshoot(level, rng):
    r, a = [3, 4, 7, 10][level], [0, 180, 180, 180][level] + round(float(rng.uniform(-40, 40)), 1)
    stages = [{"driver": "rules", "until": {"phase": [CARRY], "fingers": ["holding"], "target_xy_below": 6},
               "script": [{"op": "servo", "ref": "target", "r_cm": r, "angle_deg": a, "angle_ref": "approach", "tol_cm": 0.4}]}]
    return stages, {"offset_cm": r, "angle_from_approach_deg": a}


# --- placement --------------------------------------------------------------------------------
def descent_band_offset(level, rng):
    r, h, a = [0.3, 1.2, 1.8, 2.4][level], pick(rng, [12, 10, 8, 6]), angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "servo", "ref": "target", "r_cm": r, "angle_deg": a, "height_cm": h, "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "height_cm": h, "angle_deg": a}


def push_during_descent(level, rng):
    push, steps, h, a = [0, 0.6, 0.9, 1.35][level], [0, 1, 1, 2][level], pick(rng, [10, 7, 4.5]), angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [PLACE], "fingers": ["holding"], "gz_below": h},
               "script": [{"op": "push", "magnitude": push, "angle_deg": a, "steps": steps}] if steps else []}]
    return stages, {"push": push, "push_steps": steps, "height_below_cm": h, "angle_deg": a}


def stack_placement_offset(level, rng):
    r, a = [0.3, 1.0, 1.6, 2.2][level], angle(rng)
    stages = [{"driver": "rules", "until": {"cube": 2, "phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "servo", "ref": "target", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "angle_deg": a}


# --- releasing --------------------------------------------------------------------------------
def release_at_ball_edge(level, rng):
    r, a = [1.0, 3.0, 3.8, 4.6][level], angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "servo", "ref": "target", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}, {"op": "lower_until_rest"}]}]
    return stages, {"offset_cm": r, "angle_deg": a}


def interrupted_release(level, rng):
    script = [[], [{"op": "open", "steps": 1}], [{"op": "open", "steps": 1}, {"op": "close", "steps": 3}],
              [{"op": "open", "steps": 1}, {"op": "move", "action": [0, 0, 0.95], "steps": 2, "grip": 1.0}]][level]
    stages = [{"driver": "rules", "until": {"phase": [RELEASE], "fingers": ["holding"]}, "script": script}]
    return stages, {"script": ["none", "open 1", "open 1, close 3", "open 1, lift 2 with the fingers shut"][level]}


def stack_release_offset(level, rng):
    r, a = [0.5, 1.3, 1.8, 2.3][level], angle(rng)
    stages = [{"driver": "rules", "until": {"cube": 2, "phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "servo", "ref": "target", "r_cm": r, "angle_deg": a, "tol_cm": 0.15}, {"op": "lower_until_rest"}]}]
    return stages, {"offset_cm": r, "angle_deg": a}


# --- sharpened families (after the first pilot: the conditions above were too mild for the router) -------------------
def drift_aligned_descent(level, rng):
    """The oscillation of the source rollouts needs the offset on the side the arm drifts to while lowering."""
    r, h, spread = [0.6, 1.1, 1.5, 1.9][level], pick(rng, [12, 10, 8]), round(float(rng.uniform(-25, 25)), 1)
    stages = [{"driver": "rules", "until": {"phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "probe_drift"},
                          {"op": "servo", "ref": "target", "r_cm": r, "angle_deg": spread, "angle_ref": "drift", "height_cm": h, "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "height_cm": h, "angle_from_drift_deg": spread}


def drift_aligned_stack_descent(level, rng):
    r, spread = [0.5, 0.9, 1.3, 1.7][level], round(float(rng.uniform(-25, 25)), 1)
    stages = [{"driver": "rules", "until": {"cube": 2, "phase": [PLACE], "fingers": ["holding"]},
               "script": [{"op": "probe_drift"}, {"op": "servo", "ref": "target", "r_cm": r, "angle_deg": spread, "angle_ref": "drift", "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "angle_from_drift_deg": spread}


def corner_grasp(level, rng):
    """A grasp across the corners of the cube: the source slips with a closure of 0.38 to 0.52 had 20 to 30 degrees."""
    target, closed = [5, 20, 32, 43][level], pick(rng, [False, True])
    script = [{"op": "yaw_to", "target_deg": target}]
    if closed:
        script.append({"op": "close", "steps": 8, "until_hold": True})
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}]
    return stages, {"yaw_misalignment_deg": target, "scripted_close": closed}


def pad_edge_grasp(level, rng):
    """A grasp with the cube at the edge of the finger pads: the source slips with a normal closure had 1.7 to 2.0 cm."""
    r, axis = [0.5, 1.0, 1.3, 1.6][level], pick(rng, [0, 180])       # 90 and 270 are the closing axis: the fingers centre the cube
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": axis, "angle_ref": "gripper_yaw", "tol_cm": 0.15},
                          {"op": "close", "steps": 8, "until_hold": True}]}]
    return stages, {"offset_cm": r, "angle_from_gripper_yaw_deg": axis}


def descent_onto_cube_edge(level, rng):
    r, axis, gap = [0.8, 1.5, 1.8, 1.95][level], pick(rng, [0, 90, 180, 270]), pick(rng, [4.5, 3.5])
    stages = [{"driver": "rules", "until": {"phase": [ABOVE], "fingers": ["open"], "cube_gap_below": gap},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": axis, "angle_ref": "gripper_yaw", "tol_cm": 0.15}]}]
    return stages, {"offset_cm": r, "angle_from_gripper_yaw_deg": axis, "gap_below_cm": gap}


def low_close_approach(level, rng):
    r, h, a = [6, 4.2, 3.6, 3.2][level], [6, 2.8, 2.5, 2.3][level], angle(rng)
    stages = [{"driver": "rules", "until": {"phase": [APPROACH], "fingers": ["open"], "cube_xy_below": 14},
               "script": [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "angle_ref": "approach", "height_cm": h, "z_after_xy": True,
                           "max_steps": 45}]}]
    return stages, {"distance_cm": r, "height_cm": h, "angle_deg": a}


# --- batch 2: families for grasping, lifting, carrying and releasing ---------------------------------------------------
def weak_grasp_carry(level, rng):
    """A weak grasp (pad-edge offset and yaw misalignment) lifted by the rules, then a sideways jolt while the router carries."""
    r, yaw_deg, jolt, at = [0.5, 1.0, 1.3, 1.5][level], [5, 18, 25, 32][level], [0, 0.6, 1.0, 1.0][level], pick(rng, [20, 12, 6])
    axis, a, steps = pick(rng, [0, 180]), angle(rng), [0, 1, 1, 2][level]
    stages = [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]},
               "script": [{"op": "yaw_to", "target_deg": yaw_deg},
                          {"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": axis, "angle_ref": "gripper_yaw", "tol_cm": 0.15},
                          {"op": "close", "steps": 8, "until_hold": True}]},
              {"driver": "rules", "until": {"phase": [CARRY], "fingers": ["holding"]}, "script": []}]
    if steps:
        stages.append({"driver": "router", "until": {"phase": [CARRY], "fingers": ["holding"], "target_xy_below": at},
                       "script": [{"op": "push", "magnitude": jolt, "angle_deg": a, "steps": steps}]})
    return stages, {"offset_cm": r, "yaw_misalignment_deg": yaw_deg, "jolt": jolt, "jolt_steps": steps, "jolt_at_cm": at, "angle_deg": a}


def on_cube_2(builder):
    """The same condition on the second cube of a two-cube scene (the first cube is placed by the rule policy)."""
    def build(level, rng):
        stages, params = builder(level, rng)
        stages[0]["until"]["cube"] = 2
        return stages, params
    return build


# name: (builder, category, origin, scene kind, yaw option or None for the manifest's draw, source selector or None)
# source selector: (template type, mechanisms) in templates/source_templates.json
FAMILIES = {
    "low_sideways_approach": (low_sideways_approach, "approaching", "sourced", "single", None, ("failure", ["cube_pushed"])),
    "cube_moves_during_approach": (cube_moves_during_approach, "approaching", "sourced", "single", None, ("recovery", ["recovery_after:nudge_cube"])),
    "start_positions": (start_positions, "approaching", "designed", "single", None, None),
    "band_edge_descent": (band_edge_descent, "above_cube_positioning", "designed", "single", None, None),
    "early_close": (early_close, "above_cube_positioning", "sourced", "single", None, ("recovery", ["recovery_after:early_close"])),
    "shift_during_descent": (shift_during_descent, "above_cube_positioning", "sourced", "single", None, ("recovery", ["recovery_after:nudge_cube"])),
    "offcentre_close": (offcentre_close, "grasping", "sourced", "single", None, ("recovery", ["recovery_after:offcentre_close"])),
    "wedged_close": (wedged_close, "grasping", "sourced", "single", "none", ("failure", ["wedged_close", "repeated_empty_close"])),
    "repeated_closes": (repeated_closes, "grasping", "sourced", "single", None, ("recovery", ["recovery_after:repeated_close"])),
    "weak_grasp_lift": (weak_grasp_lift, "lifting", "sourced", "single", None, ("failure", ["hold_lost_slip"])),
    "loosened_grip_lift": (loosened_grip_lift, "lifting", "designed", "single", None, None),
    "offcentre_grasp_carry": (offcentre_grasp_carry, "carrying", "sourced", "single", "none", ("failure", ["hold_lost_slip"])),
    "drop_during_carry": (drop_during_carry, "carrying", "sourced", "single", None, ("recovery", ["recovery_after:drop"])),
    "carry_height_edge": (carry_height_edge, "carrying", "designed", "single", None, None),
    "carry_overshoot": (carry_overshoot, "carrying", "designed", "single", None, None),
    "descent_band_offset": (descent_band_offset, "placement", "sourced", "single", None, ("failure", ["descent_band_oscillation"])),
    "push_during_descent": (push_during_descent, "placement", "sourced", "single", None, ("recovery", ["recovery_after:target_offset", "recovery_after:descent_drift"])),
    "stack_placement_offset": (stack_placement_offset, "placement", "designed", "two", None, None),
    "release_at_ball_edge": (release_at_ball_edge, "releasing", "designed", "single", None, None),
    "interrupted_release": (interrupted_release, "releasing", "designed", "single", None, None),
    "stack_release_offset": (stack_release_offset, "releasing", "designed", "two", None, None),
    "drift_aligned_descent": (drift_aligned_descent, "placement", "sourced", "single", None, ("failure", ["descent_band_oscillation"])),
    "drift_aligned_stack_descent": (drift_aligned_stack_descent, "placement", "designed", "two", None, None),
    "corner_grasp": (corner_grasp, "grasping", "sourced", "single", "none", ("failure", ["hold_lost_slip", "wedged_close"])),
    "pad_edge_grasp": (pad_edge_grasp, "carrying", "sourced", "single", "none", ("failure", ["hold_lost_slip"])),
    "descent_onto_cube_edge": (descent_onto_cube_edge, "above_cube_positioning", "sourced", "single", None, ("failure", ["cube_pushed"])),
    "low_close_approach": (low_close_approach, "approaching", "sourced", "single", None, ("failure", ["cube_pushed"])),
    "weak_grasp_carry": (weak_grasp_carry, "carrying", "sourced", "single", "none", ("failure", ["hold_lost_slip"])),
    "pad_edge_grasp_stack": (on_cube_2(pad_edge_grasp), "carrying", "designed", "two", "none", None),
    "corner_grasp_stack": (on_cube_2(corner_grasp), "grasping", "designed", "two", "none", None),
}
