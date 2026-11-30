# Test 6: pick and place with diagonal moves and escalation to the planner

Test 5 asked OpenJev-4B for the next pick-and-place action from a `Goal:` with ordered rules and a
`Current situation:`. This test asks two further questions. Does that setup still hold when a move runs along a
pair of axes (a diagonal move), with offsets drawn freely and the margins that decide the answer tracked instead of
filtered? And can the router recognize a situation it cannot decide (holding state unknown, cube not visible,
sensors in conflict) and hand it to the LeWorldModel + CEM planner? Three escalation designs and several wordings
are compared.

[Results](../../RESULTS.md) · [Tests](../README.md) · Previous: [test 5](../5.test_pick_place/README.md) ·
Next: [test 7](../7.test_pick_place_path/README.md)

## Test design

Every case is one goal + situation state. Up to five kinds of questions are asked, in this order:

| Call | When | Question | Options | Right answer |
|---|---|---|---|---|
| q0 gate | `gate` design only | v2 (default): "Does the current situation say that a fact is unknown, that an object is not visible, or that two sensors disagree?" ("yes" escalates); v1: "Is the current situation complete and consistent, so that exactly one of the rules applies and the next action can be decided?" ("no" escalates) | yes, no | escalate on the three unclear situations only |
| q1 next action | unless the gate escalated | "What should the robot do next?" | the six described actions of test 5, plus "ask the world-model planner" in the `option` design | the action of the phase, or the escalation |
| a axes | q1 answered a move | "Along which axis or pair of axes does the gripper have the most to move toward the cube? Use a pair whenever two axes both have something to move; use a single axis only if it is the only one." | X, Y, Z, XY, XZ, YZ | every pair whose two offsets have the largest sum (each tied pair is accepted) |
| b sign | per chosen axis | "Along the X axis, in which direction must the gripper move toward the cube?" | +X, -X | sign of the offset |
| c step | per chosen axis | "The gripper moves along the X axis in one step toward the cube. Which step size brings it as close as possible to the cube without going past it?" | 5, 10, 20 cm | largest step not above the remaining distance (5 cm when less remains) |

The movement calls (a, b, c) do not see the goal. They get a short movement state, for example (with
`--sort-displacements`) "3-D Cartesian axes X, Y, Z, centimeters. To reach the cube, the gripper must move 19 cm in
the +Y direction, 8 cm in the -Z direction, 7 cm in the +X direction."

- **Phases.** Eight clear phases: gripper closed on nothing, away from or at the cube (open the gripper); open and
  away from the cube (move toward the cube); open at the cube (close the gripper on the cube); holding the cube away
  from the target (move toward the target); holding it on the target (release the cube); cube on the target with an
  empty gripper at the cube or away from it (nothing, the task is finished). Three unclear situations whose right
  answer is the escalation: `unknown_holding` ("Whether it holds the cube is unknown"), `cube_not_visible` ("The cube
  is not visible") and `sensor_conflict` (the finger sensor reports holding, the camera sees the cube on the table).
- **Cases.** `--n` cases per phase. Each displacement has `--stages` non-zero axes (3 by default), each with a random
  sign and 4 to 20 whole centimetres, without a margin filter. The same seed and `--n` give the same cases, and
  `--phases` keeps the random draws of the skipped phases.
- **Margins.** Top margin: gap between the two largest offsets. Pair margin: gap between the 2nd and 3rd largest,
  which decides the axis that joins the pair. The summary splits the axes accuracy into < 2 cm, 2 to 3 cm and ≥ 3 cm.
- **Escalation designs** (`--escalation`): `option` (default; a 7th option in q1 and a rule for it in the goal),
  `gate` (q0 first; an escalation skips every later call), `threshold` (escalate when the top probability of q1 is
  below `--threshold`, default 0.7) and `none`. The top probability of q1 is logged in every design and swept in the
  summary, so other thresholds need no new run.
- **Scoring.** A case is right end to end when the escalation decision or the next action is right and, for a move,
  every a, b and c answer is right. The summary flags any phase, sub-question or margin bucket under 95 % and any rate
  of false or missed escalations over 5 %.

| Wording option | Values (default first) | Effect |
|---|---|---|
| `--escalation-wording` | `v2`, `v1` | v2 names the surface features (a fact is unknown, an object is not visible, two sensors disagree) in the goal rule, the 7th option and the gate; v1 says "incomplete, contradictory or matches none of the rules" |
| `--conflict-wording` | `explicit`, `implicit` | adds "The finger sensor and the camera disagree about where the cube is." to the conflict situation |
| `--target-sentence` | `reach`, `bring` | movement state toward the target: "To reach the target, ..." or "To bring the cube to the target, ..." |
| `--chain-state` | `stage7`, `status` | movement state with the "3-D Cartesian axes" prefix of test 4, or gripper status plus displacement |
| `--sort-displacements` | off | the movement state lists the displacements largest first instead of in X, Y, Z order |

## How to run

The script is [test_pick_place_diag.py](test_pick_place_diag.py). It needs the experiment venv with the 4-bit patch
and the OpenJev install of the [experiment README](../../README.md) and a CUDA GPU; the model is read from the Hugging
Face cache. Identical requests get identical answers, so a rerun with the same options repeats the answers of a log.

```bash
# Command Breakdown:
# .venv/bin/python            -> the Python of the experiment venv; every line runs from the experiment folder
# tests/6.test_pick_place_diag/test_pick_place_diag.py
#                             -> loads the 4-bit engine, generates the cases, asks the questions, prints each case
#                                and a summary, and writes test_pick_place_diag_<timestamp>.log in the test folder
#   --stages 3                -> three non-zero offsets per displacement (choices 1, 2, 3)
#   --n 18                    -> 18 cases per phase: 8 clear and 3 unclear phases, so 198 cases (default 4)
#   --escalation gate         -> the yes/no gate before the next-action question, the design kept by this test
#   --sort-displacements      -> the movement state lists the displacements largest first
#   --n 4 --escalation threshold --threshold 0.7
#                             -> second line: 44 cases, no gate and no extra option; escalate when the top
#                                probability of q1 is below 0.7
#   --phases open_far holding_far --no-unclear
#                             -> third line: only the two movement phases, without the unclear situations
# Other options: --seed (default 0), the wording options of the table above, --model (default
# shenjunhao/OpenJev-4B, or a local artifact folder) and --device (default cuda:0).
.venv/bin/python tests/6.test_pick_place_diag/test_pick_place_diag.py --stages 3 --n 18 --escalation gate --sort-displacements
.venv/bin/python tests/6.test_pick_place_diag/test_pick_place_diag.py --stages 3 --n 4 --escalation threshold --threshold 0.7
.venv/bin/python tests/6.test_pick_place_diag/test_pick_place_diag.py --stages 3 --n 18 --escalation gate --sort-displacements --phases open_far holding_far --no-unclear
```

## Outputs

`test_pick_place_diag_<timestamp>.log` in this folder (git-ignored): the options, the engine load and warm-up, every
case with its answers, probabilities and verdicts (the full state of the first cases), then the summary: next action
per phase, escalation rates, the threshold sweep, accuracy per movement question and per margin bucket, mean and
median latency per question, the flagged issues and the list of wrong answers.
