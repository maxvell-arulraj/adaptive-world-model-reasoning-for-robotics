"""The question wordings of test 12, applied on top of the step options of test 11 (0.5, 1 and 2 cm).

Test 11 shows two weak answers of the router with the options 0.5, 1 and 2 cm:

* with 10 cm or more to go it answers 1 cm on 526 of 569 steps, where the largest option (2 cm) is expected: the
  question "Which step size brings it as close as possible without going past it?" says nothing about a distance
  larger than every option;
* with 0.5 cm left on one axis it drops that axis (95 of the 96 axes errors).

Test 12 rewrites the two questions concerned, and nothing else:

* ``step``: the step question and the descriptions of its options;
* ``axes``: the axes question, which now says that 0.5 cm counts;
* ``both``: the two changes together;
* ``distance``: ``both``, with the distance left on the axis written into each step question. In the other variants
  that distance appears only in the situation sentence, which can hold two axes;
* ``two_options``: ``both`` with the step options 0.5 and 2 cm only (1 cm removed), a quick try on the answer at
  long range, where the router hesitates between 1 and 2 cm;
* ``none``: the wording of test 11, to check that this code path reproduces the runs of test 11.

The option keys ("0.5 cm", "1 cm", "2 cm", "X", "Y", "XY") are unchanged, so decoding and scoring are those of test 11.
``apply_wording`` installs the change in the running process only; the source files of tests 8, 9 and 11 are not edited.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST11 = HERE.parent / "11.test_step_options"
sys.path.insert(0, str(TEST11))
import step_options as so  # noqa: E402  (test 11: options 0.5, 1, 2 cm and the paths of tests 8 and 9)

VARIANTS = ("none", "step", "axes", "both", "distance", "two_options")
NEW_STEP = ("step", "both", "distance", "two_options")
NEW_AXES = ("axes", "both", "distance", "two_options")
TWO_OPTIONS_CM = [0.5, 2]
VARIANT_FOLDERS = {v: f"wording-{v}" for v in VARIANTS}

STEP_OLD = "Which step size brings it as close as possible without going past it?"
STEP_NEW = "Pick the largest step size that does not go past it. If the distance is larger than every option, pick the largest option."
STEP_CRITERIA_NEW = {
    "0.5 cm": "move 0.5 cm along the axis, when less than 1 cm is left",
    "1 cm": "move 1 cm along the axis, when 1 or 1.5 cm is left",
    "2 cm": "move 2 cm along the axis, when 2 cm or more is left",
}
STEP_CRITERIA_TWO = {
    "0.5 cm": "move 0.5 cm along the axis, when less than 2 cm is left",
    "2 cm": "move 2 cm along the axis, when 2 cm or more is left",
}
AXES_OLD = "Use the pair whenever both axes have something to move;"
AXES_NEW = "Use the pair whenever both axes have something to move, even 0.5 cm;"
DISTANCE_CLAUSE = ", and the distance left along this axis is {d} cm"   # inserted before the full stop of the first sentence


def reword(body: dict | None, variant: str, move: dict | None = None) -> dict | None:
    """The movement request of test 11 with the questions of the chosen variant (move: the expected move, for its distances)."""
    if body is None or variant == "none":
        return body
    for key, q in body["questions"].items():
        if key.startswith("step_") and variant in NEW_STEP:
            assert STEP_OLD in q["instructions"], q["instructions"]
            new = STEP_NEW
            if variant == "distance":
                d = move["remaining_cm"].get(key[-1], 0)   # an axis with nothing to move is absent: 0 cm
                assert q["instructions"].endswith(". " + STEP_OLD), q["instructions"]
                new = DISTANCE_CLAUSE.format(d=d) + ". " + STEP_NEW
                q["instructions"] = q["instructions"][: -len(". " + STEP_OLD)] + new
            else:
                q["instructions"] = q["instructions"].replace(STEP_OLD, new)
            criteria = STEP_CRITERIA_TWO if variant == "two_options" else STEP_CRITERIA_NEW
            assert set(q["criteria"]) == set(criteria), q["criteria"]
            q["criteria"] = dict(criteria)
        elif key == "axes" and variant in NEW_AXES:
            assert AXES_OLD in q["instructions"], q["instructions"]
            q["instructions"] = q["instructions"].replace(AXES_OLD, AXES_NEW)
    return body


def apply_wording(variant: str, two_cubes: bool = False) -> None:
    """Install the options of test 11 and the wording of the variant in the modules of test 9 (this process only)."""
    assert variant in VARIANTS, variant
    so.apply_new_ladder(two_cubes=two_cubes)
    if variant == "two_options":   # same list objects as the ones test 11 fills: options, expected step and log follow
        import extract_episode as ee
        import test_episode_replay as ter

        ee.STEP_SIZES[:] = TWO_OPTIONS_CM
        ter.STEP_OPTIONS.clear()
        ter.STEP_OPTIONS.update({f"{v} cm": f"move {v} cm along the axis" for v in ee.STEP_SIZES})
    import closed_loop as cl

    modules = [cl]
    if two_cubes:
        import stack_two_cubes as st

        modules.append(st)
    for m in modules:
        base = m.movement_request

        def movement_request(action: str, rec: dict, _base=base):
            body, move = _base(action, rec)
            return reword(body, variant, move), move

        m.movement_request = movement_request


def wording_record(variant: str) -> dict:
    """What the run JSON stores about the wording, so that each run says which questions it was asked."""
    step = variant in NEW_STEP
    axes = variant in NEW_AXES
    return {"variant": variant,
            "step_question": (DISTANCE_CLAUSE + ". " if variant == "distance" else "") + (STEP_NEW if step else STEP_OLD),
            "step_options_cm": TWO_OPTIONS_CM if variant == "two_options" else so.LADDERS["new"],
            "step_criteria": (STEP_CRITERIA_TWO if variant == "two_options" else STEP_CRITERIA_NEW) if step
            else {f"{v} cm": f"move {v} cm along the axis" for v in so.LADDERS["new"]},
            "axes_rule": AXES_NEW if axes else AXES_OLD}


def tag_latest_run(out_dir: Path, variant: str) -> Path | None:
    """Add the wording record to the newest run JSON under out_dir (the run that has just ended)."""
    import json

    runs = sorted(p for p in out_dir.glob("*/*.json") if not p.name.endswith("_replay.json"))
    if not runs:
        return None
    path = max(runs, key=lambda p: p.parent.name)   # folder names start with the timestamp
    data = json.loads(path.read_text())
    data["question_wording"] = wording_record(variant)
    path.write_text(json.dumps(data, indent=1))
    return path
