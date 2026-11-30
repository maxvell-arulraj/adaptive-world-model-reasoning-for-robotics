# Test 9, setup 2: extended episode setup

[Test 9 overview](../README.md) · [Setup 1](../1.classic_episode_setup/README.md) · [All tests](../../README.md) ·
[Experiment README](../../../README.md) · [Results](../../../RESULTS.md)

**Question.** With two cubes in the scene, can the loop of setup 1, unchanged and with the same nine options, stack
them on the single target: cube 1 on the target area, then cube 2 on top of cube 1?

## Scene and reference

- The arm, cube 1 and the target come from the stored first state of one episode (42 by default), cube 2 from the
  first cube position of another (43 by default), at rest; the two-cube env of OGBench (`cube-double`), cube 1 red,
  cube 2 blue.
- No expert stacks: `cube_single_expert.h5` holds single-cube episodes only. The rule-policy run is generated in the
  simulator from hand-written rules, so "right" means agreement with these rules and the stack is judged on its own
  tolerances. The expert of the first episode serves for the cube 1 segment (steps, path deviation), the expert of the
  second for the phase counts of a second pick and place.

## The two-cube mapping

- **Perception once per cube.** `build_state` runs twice on the same simulator state: cube 1 with the target area,
  cube 2 with the top of cube 1 as target (cube 1's position plus 4 cm, the cube side).
- **The cube to handle now.** A cube the gripper holds, or is closing on, stays current whatever the placement flags
  say; otherwise cube 1 until it is placed (on the target area, resting on the table) and let go, then cube 2.
- **The test 8 rules on that cube.** Same order and labels; "rests on the table" becomes "rests there" (the table for
  cube 1, the top of cube 1 for cube 2); "finished" needs both cubes placed and the fingers fully open. A held cube
  inside the target ball but off its centre is lowered onto the target instead of lifted again.
- **Stack tolerances.** Cube 2 reads "on the target" only within 1.5 cm sideways of the stack position; it counts as
  stacked within 2 cm sideways and 1 cm in height of the top of cube 1.
- **Reach of a cube on the stack.** A cube whose centre is above the gripper reference, within 1 cm sideways and up to
  3 cm higher, reads "between the fingers".
- **Carry offset.** While holding, "the gripper must move" and "above the target" are computed from the position of
  the held cube, which sits up to 2 cm off the gripper reference inside the fingers.
- **Additions to the action mapping**, logged per step: a *clearance* lift (an empty gripper lower than 7 cm, within
  3 cm sideways of a cube, asked a horizontal step of 5 cm or more, lifts 2 cm instead, so the fingers do not drag a
  placed cube); a *centred descent* (a lowering move also closes the sideways offset to its object, at most 0.5 of
  action, about 1 cm, per step); a close that goes on under a move answer (+1 stays on the gripper channel while the
  fingers close).

## Goal and situation text

The goal is the test 8 goal written for two cubes: pick them up one at a time and stack them, cube 1 on the target,
then cube 2 on top of cube 1; "the cube" and "the target" mean the cube to handle now and where it must go. The
situation keeps the test 8 template for that cube, opened by a two-cube overview (where each cube is, which one is
handled now, where it must go), with no distance sentence for the other cube. While the held cube is too low to carry,
the text ends with "It is too low to carry the cube. The only possible action is to lift the cube straight up: it
cannot be carried until the gripper is high.", with no sentence about the cube after it. The nine option names are
unchanged; three descriptions that said "the table" now say "rests there", "is on the target and rests there" and
"both cubes are placed on the target, one on the other, and the gripper holds nothing".

## Scripts

| File | Role |
|---|---|
| [stack_two_cubes.py](stack_two_cubes.py) | one two-cube run, `--policy rules` or `openjev`; imports the simulator helpers and the action mapping of setup 1, the rules of test 8 and the perception code of the converter |
| [replay_run.py](replay_run.py) | replays the logged actions of a run without the model and checks that they reproduce it, then lifts the gripper clear with open fingers, lets the scene settle and measures both cubes (a run ends with the gripper still around the top cube) |

## How to run

From the experiment folder, in the shared venv of test 9. Scenes: 42 + 43, then 51 + 52, 53 + 56, 54 + 55, 57 + 58.

```bash
# Command Breakdown:
# cd tests/9.test_closed_loop     -> move into the test 9 folder, where the shared venv lives
# MUJOCO_GL=egl                   -> set for each command only: off-screen MuJoCo rendering through EGL (no display)
# .venv/bin/python 2.extended_episode_setup/stack_two_cubes.py
#                                 -> one two-cube run with the Python of the shared venv
#   --policy rules|openjev        -> rules: the labels drive the loop (no model); openjev: the router (default)
#   --episode N                   -> optional: episode of the arm, cube 1 and the target (default 42)
#   --cube2-episode N             -> optional: episode whose first cube position gives cube 2 (default 43)
#   --max-steps, --stall-steps, --finished-patience, --cm-per-unit, --no-images, --microbatch, --execution-mode,
#   --model, --device             -> optional: as in setup 1 (the step cap defaults to 3 x the two expert cycles)
# .venv/bin/python 2.extended_episode_setup/replay_run.py <run>.json
#                                 -> replay one run JSON without the model and check the stack (<run>: a run folder name)
cd tests/9.test_closed_loop
MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/stack_two_cubes.py --policy rules
MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/stack_two_cubes.py --policy openjev --episode 51 --cube2-episode 52
MUJOCO_GL=egl .venv/bin/python 2.extended_episode_setup/replay_run.py 2.extended_episode_setup/runs/<run>/<run>.json
```

## Outputs (git-ignored)

- `runs/<timestamp>_episodes-<a>-<b>_<policy>/`: the JSON (one entry per visited state with the perception dicts of
  both cubes, the situation text, the answers, the OGBench action and the realized move), the log and `images/`.
- `<run>_replay.log` and `<run>_replay_frames/` next to the run JSON, from `replay_run.py`.

## Limits of the design

- Code picks the cube to handle and writes it in the situation: the model never decides to switch cubes, and "placed"
  comes from code. The stop is rule-based, as in setup 1: a run ends when the rules read "finished".
- The centred descent, the clearance lift and the carry offset are code, not model decisions; yaw is not commanded.

Results: [RESULTS.md](../../../RESULTS.md).
