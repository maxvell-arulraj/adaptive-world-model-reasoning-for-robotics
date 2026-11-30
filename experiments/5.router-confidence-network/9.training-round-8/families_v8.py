"""The grasp setups of round 8: repeated disturbances, strong twists, undisturbed grasps, and where each may be used.

**Repeats.** A setup makes the first bad grasp; **repeat stages** wait for the router's own next tries and disturb them
again; after the last repeat the router drives freely. One repeat, all stages driven by the router: (wait until a try
is under way;) wait until that try has failed and the router comes back to the cube with open fingers (rule phase
approach, above or close, the same cube); then the disturbance:

* ``pad_nudge``: as the router's fingers start closing, the cube is shifted along the finger pads (0 or 180 degrees
  from the gripper yaw, plus a spread), so the close lands near the pad edge;
* ``pre_close_shift``: while the open gripper is at the cube, before the close, the cube is shifted in any direction.

When the setup itself closes the fingers, the first repeat skips the "try under way" gate: the setup's close is that
try (trial 1 lost the first repeat whenever that close ended without a hold). A shift is a state change, not an
executed step: the router's decision windows are not cut by it, and labels v5.0 attribute no error to the router
within three steps of it.

**Strong twist** (after trial 1 and the run labels of rounds 3 to 8): the true failures that spread over many scenes
come from a grasp twisted against the cube with the cube at the pad edge; on the three scenes that concentrate the
``pad_edge_grasp`` failures (36, 91, 3) the natural twist at the hand-over is 28 to 35 degrees, against about 20
elsewhere. The strong-twist setups recreate that condition on any scene: twist 28 to 40 degrees (``yaw_to``; the yaw
option ``none`` keeps the twist for every later try), cube at the pad edge, and either a scripted close or the router's
own close.

**Undisturbed grasps** (``nominal_*``): the router takes over at the grasp with nothing changed, for success cases.

| Family | Setup | Repeats | Scene | Allowed in |
|---|---|---|---|---|
| ``edge_twist_repeat`` | twisted pad-edge grasp of round 7 (twist up to 28 degrees) | ``pad_nudge`` x 1, 2, 3, 5 | single | development, final pool |
| ``nudge_repeat`` | cube shifted along the pads as the close starts | ``pad_nudge`` x 1, 2, 3, 5 | single | development, final pool |
| ``mixed_repeat`` | one of the two above | mixed x 1, 2, 3, 5 | single | development, final pool |
| ``twist_edge_strong`` | twist 28 to 40 degrees, pad edge, scripted close | ``pad_nudge`` x 0 to 3 | single | development, final pool |
| ``twist_edge_router_close`` | twist 28 to 40 degrees, pad edge, the router closes | ``pad_nudge`` x 0 to 3 | single | development, final pool |
| ``twist_nudge_at_close`` | twist 28 to 40 degrees, cube shifted along the pads as the close starts | ``pad_nudge`` x 0 to 3 | single | development, final pool |
| ``nominal_single`` | nothing changed, the router from the grasp | none | single | development, final pool |
| ``*_stack`` (five) | the setups above on the second cube | as above | two | synthetic held-out set |
| ``*_first`` (three) | the setups above on the first cube of a two-cube scene | as above | two | synthetic held-out set |
| ``nominal_stack`` | nothing changed, the router from the grasp of the second cube | none | two | synthetic held-out set, final pool |
| ``slip_grasp`` (trial 3) | twist 28 to 35 degrees, cube 0.9 to 1.6 cm from the pad centre, scripted close | ``pad_nudge`` x 0 to 3 | single | development, final pool |
| ``high_router_close_first`` / ``_stack`` (trial 3) | gripper 0.6 to 1.2 cm above the usual close height over a centred cube, the router closes | none | two | development, final pool |

``ALL`` adds the round 7 grasp families (``families_v7``), allowed in the development splits and the final pool.
Every variant draws its repeats, and every repeat its own shift inside the range of the level, its direction and,
for ``pre_close_shift``, its delay. Distances in cm, angles in degrees.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
sys.path.insert(0, str(HERE.parent / "6.training-round-5"))
import families as f5  # noqa: E402
import families_v7 as f7  # noqa: E402

APPROACH, ABOVE, CLOSE = f5.APPROACH, f5.ABOVE, f5.CLOSE
LEVELS = f5.LEVELS
REPEATS = [1, 2, 3, 5]                                           # trial 1 families
REPEATS_STRONG = [0, 1, 2, 3]                                    # strong-twist families: the twist itself stays
PAD_SHIFT = {1: (0.6, 1.0), 2: (0.9, 1.4), 3: (1.2, 1.8)}        # cm along the pads, per level
PRE_SHIFT = {1: (1.0, 1.6), 2: (1.5, 2.2), 3: (2.0, 3.0)}        # cm in any direction, per level
PRE_DELAY = [0, 1]                                               # router steps at the cube before the shift (trial 1: up to 4 missed the close)
TWIST = {1: (28, 32), 2: (32, 36), 3: (36, 40)}                  # degrees of yaw misalignment, per level
EDGE = {1: (0.8, 1.1), 2: (1.0, 1.3), 3: (1.2, 1.5)}             # cm from the pad centre along the pads, per level
# trial 3, from the 2676 grasp attempts of the training and validation runs: a held grasp slips after the lift in about
# one scripted close out of five at a twist of 28 to 36 degrees with the cube 0.8 cm or more from the pad centre; past
# 36 degrees the close mostly ends empty instead
SLIP_TWIST = {1: (28, 31), 2: (30, 33), 3: (32, 35)}
SLIP_EDGE = {1: (0.9, 1.2), 2: (1.1, 1.4), 3: (1.3, 1.6)}
# trial 3: the stuck chains (one never-fixed chain of 3 to 41 tries) are two-cube runs where the router closes about
# 1 cm above the usual height and loses the cube on the table; such closes lose it about half of the time in two-cube
# scenes, against 19 % in single-cube scenes
HIGH_UP = {1: (0.6, 0.8), 2: (0.8, 1.0), 3: (1.0, 1.2)}         # cm above the usual close height, per level
DEVELOPMENT_SPLITS = ("train", "val", "test", "heldout_final")


def repeat_stages(kind: str, cube: int, level: int, rng: np.random.Generator, spread_deg: float, gate_try: bool = True) -> tuple[list, dict]:
    """The stages of one repeat on ``cube`` and the record of what it does."""
    lv = max(1, level)
    wait_try = {"driver": "router", "until": {"cube": cube, "fingers": ["closing", "holding"]}, "script": []}
    wait_retry = {"driver": "router", "until": {"cube": cube, "fingers": ["open"], "phase": [APPROACH, ABOVE, CLOSE]}, "script": []}
    if kind == "pad_nudge":
        r = round(float(rng.uniform(*PAD_SHIFT[lv])), 2)
        a = round(f5.pick(rng, [0, 180]) + float(rng.uniform(-spread_deg, spread_deg)), 1)
        fire = {"driver": "router", "until": {"cube": cube, "fingers": ["closing"], "phase": [ABOVE, CLOSE]},
                "script": [{"op": "nudge", "r_cm": r, "angle_deg": a, "angle_ref": "gripper_yaw"}]}
        rec = {"kind": kind, "shift_cm": r, "angle_from_gripper_yaw_deg": a}
    elif kind == "pre_close_shift":
        r, a, d = round(float(rng.uniform(*PRE_SHIFT[lv])), 2), f5.angle(rng), f5.pick(rng, PRE_DELAY)
        fire = {"driver": "router", "until": {"cube": cube, "fingers": ["open"], "phase": [ABOVE, CLOSE], "cube_xy_below": 2.5, "after_steps": d},
                "script": [{"op": "nudge", "r_cm": r, "angle_deg": a, "angle_ref": "world"}]}
        rec = {"kind": kind, "shift_cm": r, "angle_deg": a, "delay_steps": d}
    else:
        raise ValueError(kind)
    return ([wait_try] if gate_try else []) + [wait_retry, fire], rec


def with_repeats(setup, cube: int, kinds: list[str] | None, spread_deg: float, setup_closes: bool = True, repeats: list[int] = REPEATS):
    """A family: a setup on ``cube``, then the repeats (``kinds`` None: each repeat draws its kind)."""
    def build(level, rng):
        stages, params = setup(level, rng)
        stages = [dict(s, until=dict(s["until"])) for s in stages]
        if cube == 2:
            stages[0]["until"]["cube"] = 2
        n = f5.pick(rng, repeats)
        reps = []
        for k in range(n):
            kind = kinds[k % len(kinds)] if kinds else f5.pick(rng, ["pad_nudge", "pre_close_shift"])
            st, rec = repeat_stages(kind, cube, level, rng, spread_deg, gate_try=not (k == 0 and setup_closes))
            stages += st
            reps.append(rec)
        return stages, {"setup": params, "repeats": n, "disturbed_tries": n + int(setup_closes or n > 0), "repeat_list": reps}
    return build


def mixed_setup(level, rng):
    """One of the two setups that gave most of the round 7 problems, drawn per variant."""
    name = f5.pick(rng, ["edge_twist_grasp", "nudge_at_close"])
    stages, params = f7.FAMILIES[name][0](level, rng)
    return stages, {"setup_family": name, **params}


def twist_edge(close: bool, twist: dict = TWIST, edge: dict = EDGE):
    def setup(level, rng):
        lv = max(1, level)
        yaw, r = round(float(rng.uniform(*twist[lv])), 1), round(float(rng.uniform(*edge[lv])), 2)
        axis = round(f5.pick(rng, [0, 180]) + float(rng.uniform(-15, 15)), 1)
        script = [{"op": "yaw_to", "target_deg": yaw},
                  {"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": axis, "angle_ref": "gripper_yaw", "tol_cm": 0.15}]
        if close:
            script.append({"op": "close", "steps": 8, "until_hold": True})
        return ([{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}],
                {"yaw_misalignment_deg": yaw, "offset_cm": r, "angle_from_gripper_yaw_deg": axis, "scripted_close": close})
    return setup


def twist_nudge_setup(level, rng):
    lv = max(1, level)
    yaw, shift = round(float(rng.uniform(*TWIST[lv])), 1), round(float(rng.uniform(*PAD_SHIFT[lv])), 2)
    closes, axis = f5.pick(rng, [1, 2]), round(f5.pick(rng, [0, 180]) + float(rng.uniform(-30, 30)), 1)
    script = [{"op": "yaw_to", "target_deg": yaw}, {"op": "close", "steps": closes},
              {"op": "nudge", "r_cm": shift, "angle_deg": axis, "angle_ref": "gripper_yaw"}]
    return ([{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}],
            {"yaw_misalignment_deg": yaw, "shift_cm": shift, "close_steps_before": closes, "angle_from_gripper_yaw_deg": axis})


def nominal_setup(level, rng):
    return [{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": []}], {"nominal": True}


def high_router_close_setup(level, rng):
    """The gripper centred over the cube, then raised by 0.6 to 1.2 cm; the router closes (half of the variants get one
    scripted close step first, so the close starts at the raised height)."""
    lv = max(1, level)
    up, r, a, closes = round(float(rng.uniform(*HIGH_UP[lv])), 2), round(float(rng.uniform(0.0, 0.3)), 2), f5.angle(rng), f5.pick(rng, [0, 1])
    script = [{"op": "servo", "ref": "cube", "r_cm": r, "angle_deg": a, "tol_cm": 0.15},
              {"op": "move", "action": [0, 0, up / 2.1], "steps": 1}]
    if closes:
        script.append({"op": "close", "steps": closes})
    return ([{"driver": "rules", "until": {"phase": [CLOSE], "fingers": ["open"]}, "script": script}],
            {"grasp_height_offset_cm": up, "offset_cm": r, "angle_deg": a, "close_steps_before": closes})


SINGLE = {   # name: (setup, repeat kinds, spread, setup closes, repeat choices, yaw option, parent, description)
    "edge_twist_repeat": (f7.edge_twist_grasp, ["pad_nudge"], 30, True, REPEATS, "none", "edge_twist_grasp",
                          "twisted pad-edge grasp, then the cube pushed to the pad edge at every new close"),
    "nudge_repeat": (f7.nudge_at_close, ["pad_nudge"], 30, True, REPEATS, None, "nudge_at_close",
                     "cube shifted along the pads as the close starts, at every new close"),
    "mixed_repeat": (mixed_setup, None, 45, True, REPEATS, None, "edge_twist_grasp",
                     "either setup, then each new try disturbed at the close or just before it"),
    "twist_edge_strong": (twist_edge(True), ["pad_nudge"], 30, True, REPEATS_STRONG, "none", "edge_twist_grasp",
                          "strong twist (28 to 40 degrees) with the cube at the pad edge, scripted close"),
    "twist_edge_router_close": (twist_edge(False), ["pad_nudge"], 30, False, REPEATS_STRONG, "none", "edge_twist_grasp",
                                "strong twist with the cube at the pad edge, the router closes"),
    "twist_nudge_at_close": (twist_nudge_setup, ["pad_nudge"], 30, True, REPEATS_STRONG, "none", "nudge_at_close",
                             "strong twist, cube shifted along the pads as the close starts"),
    "nominal_single": (nominal_setup, ["pad_nudge"], 0, False, [0], None, "nominal_single", "nothing changed, the router from the grasp"),
    "slip_grasp": (twist_edge(True, SLIP_TWIST, SLIP_EDGE), ["pad_nudge"], 30, True, REPEATS_STRONG, "none", "edge_twist_grasp",
                   "twist 28 to 35 degrees with the cube 0.9 to 1.6 cm from the pad centre, scripted close: the hold slips after the lift"),
}
FAMILIES = {}   # name: (builder, scene kind, yaw option or None for the manifest's draw, allowed splits, parent, description)
for name, (setup, kinds, spread, closes, reps, yaw, parent, what) in SINGLE.items():
    FAMILIES[name] = (with_repeats(setup, 1, kinds, spread, closes, reps), "single", yaw, DEVELOPMENT_SPLITS, parent, what)
for name in ("edge_twist_repeat", "nudge_repeat", "mixed_repeat", "twist_edge_strong", "twist_edge_router_close"):
    setup, kinds, spread, closes, reps, yaw, parent, what = SINGLE[name]
    FAMILIES[f"{name}_stack"] = (with_repeats(setup, 2, kinds, spread, closes, reps), "two", yaw, ("heldout_synth",), "corner_grasp_stack",
                                 what + ", on the second cube")
for name in ("mixed_repeat", "twist_edge_strong", "nominal_single"):
    setup, kinds, spread, closes, reps, yaw, parent, what = SINGLE[name]
    FAMILIES[f"{name.removesuffix('_single')}_first"] = (with_repeats(setup, 1, kinds, spread, closes, reps), "two", yaw, ("heldout_synth",),
                                                         "corner_grasp_stack", what + ", on the first cube of a two-cube scene")
FAMILIES["nominal_stack"] = (with_repeats(nominal_setup, 2, ["pad_nudge"], 0, False, [0]), "two", None, ("heldout_synth", "heldout_final"),
                             "nominal_stack", "nothing changed, the router from the grasp of the second cube")
# trial 3: the too-high close in two-cube scenes, the trigger of the stuck chains (a stuck run goes to the stuck
# held-out set; the other runs are ordinary development runs)
for cube, suffix, parent in ((1, "first", "stack_release_offset"), (2, "stack", "corner_grasp_stack")):
    FAMILIES[f"high_router_close_{suffix}"] = (with_repeats(high_router_close_setup, cube, ["pad_nudge"], 0, False, [0]), "two", None,
                                               DEVELOPMENT_SPLITS, parent,
                                               f"gripper about 1 cm above the usual close height, the router closes ({'first' if cube == 1 else 'second'} cube of a two-cube scene)")

# the round 7 grasp families, unchanged, for the final pool (and any later development manifest)
ALL = dict(FAMILIES)
for name, (builder, kind, yaw, what) in f7.FAMILIES.items():
    ALL[name] = (builder, kind, yaw, DEVELOPMENT_SPLITS, name, what)
HELD_OUT_SYNTH = [f for f, v in ALL.items() if v[3] == ("heldout_synth",)]


def build(name: str, level: int, seed: int) -> tuple[list, dict]:
    return ALL[name][0](level, np.random.default_rng(seed))


def fire_stages(stages: list) -> list[int]:
    """Indices of the disturbance stages after the setup (the stages with a script)."""
    return [i for i, s in enumerate(stages) if i > 0 and s.get("script")]
