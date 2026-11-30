# Test 5: pick and place, next action from a goal and a current situation

[Tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 4](../4.test_3d_distance/README.md) · Next: [test 6](../6.test_pick_place_diag/README.md)

Tests 3 and 4 showed that OpenJev-4B reads displacements well but fails a free "what should the robot do next?".
**Question of this test: given the task as a `Goal:` and a `Current situation:` text, can the model name the next
phase of a pick-and-place task, traps included, and which wording makes that answer reliable?** A move answer is
then followed by the axis / sign / step chain of test 4 toward the named object, and the decision is scored end to end.

## Test design

| Phase | Situation | Expected action |
|---|---|---|
| `closed_empty_far` (trap) | gripper closed and empty, away from the cube | open the gripper |
| `open_far` | open and empty, away from the cube | move toward the cube |
| `closed_empty_at_cube` (trap) | closed and empty, at the cube | open the gripper |
| `open_at_cube` | open and empty, at the cube | close the gripper on the cube |
| `holding_far` | holding the cube, away from the target | move toward the target |
| `holding_at_target` | holding the cube on the target | release the cube |
| `done_at_cube` | open, cube on the target, gripper at the cube | nothing, the task is finished |
| `done_away` (trap) | open, cube on the target, gripper away from it | nothing, the task is finished |

Each phase has one right action among these six options. A second metric counts the answers "move toward the
target" while the gripper holds nothing (the failure of test 3). Stage k (1 to 3) draws `--n` cases per phase:
offsets of 4 to 20 cm on k random axes with random signs, at least 2 cm between the two largest, zero when the
gripper is at the cube or the cube on the target, written by the code as the displacement the gripper must make.
Cases are shuffled and seeded with `seed × 10 + k`, so runs with the same `--seed`, `--n` and stage share their cases.

| Option | Values (default) |
|---|---|
| `--mode` | `explore` (default): the first question only, under every combination of the four wording options below; `chain`: one value per wording option, then the movement chain |
| `--stages`, `--n`, `--seed`, `--model`, `--device` | numbers of non-zero axes, any of 1, 2, 3 (`1`); cases per phase, so 8 × n cases per stage (`4`); seed of the cases (`0`); Hugging Face id or local folder (`shenjunhao/OpenJev-4B`); GPU (`cuda:0`) |
| `--goals` | `goal` (the task in one sentence); `procedure` (+ ordered steps 1 to 5 and when the task is finished); `rules` (+ six condition → action rules); `rules_first` (the same rules "checked in this order": finished first, then "a closed empty gripper can neither grasp nor carry", so open it). Default: all |
| `--situations` | `minimal` (gripper state, "To reach the cube, the gripper must move ...", whether the cube is on the target); `predicates` (+ "Gripper at the cube: no. Cube in the gripper: no. Cube on the target: no."); `full` (+ the gripper-to-target offset as a distractor); `affordance` (finger state as what it allows: "its fingers are shut on nothing, so it cannot grasp the cube until it opens"); `affordance_v2` (task facts first, no "must move" sentence once the cube is placed). Default: all |
| `--questions` | `next` ("What should the robot do next?"); `procedure` ("Following the goal, what is the next action for the current situation?"). Default: both |
| `--labels` | `bare` (action names only); `described` (each action with a description); `described_pre` (descriptions with preconditions, e.g. "only possible if the gripper is open and at the cube"). Default: all |
| `--chain-context` | state of the movement questions: `situation` (default: the whole situation, both displacements), `full` (goal + situation) or `relevant` (only the gripper status and the displacement toward the named object) |

**Movement chain.** When the first answer is "move toward the cube" or "move toward the target", three questions
follow about that object's displacement: (a) "Along which axis does the gripper have the most to move toward the
cube?" (X / Y / Z), (b) "Along the X axis, in which direction must the gripper move toward the cube?" (+X / -X), (c)
"... Which step size brings it as close as possible to the cube without going past it?" (5 / 10 / 20 cm; right: the
largest step within the remaining distance). A case is right end to end when all four answers are right; an axis
with no offset skips (b) and (c) and counts as wrong.

## Script and how to run

[test_pick_place.py](test_pick_place.py) asks every question through `ask_openjev.ask()` of [ask_openjev.py](../../ask_openjev.py)
(execution mode `expanded`); run it from the experiment folder with the venv of the [experiment README](../../README.md).
All defaults mean 3 840 explore questions per stage (120 combinations × 32 cases), so the commands restrict the wordings.

```bash
# Command Breakdown:
# .venv/bin/python tests/5.test_pick_place/test_pick_place.py -> the test, run with the experiment venv's Python
#   --mode chain = first question + movement chain (without it: explore mode, first question only)
#   --stages <k ...> = numbers of non-zero axes, one stage after the other; --n <n> = cases per phase (8 x n per stage)
#   --goals / --situations / --questions / --labels <keys> = wordings (option table above); explore mode asks every
#       combination, chain mode stops with an argument error unless each option has exactly one value
#   --chain-context relevant = the movement questions get only the displacement toward the named object
# Line 1: explore, stage 1, 4 cases per phase: 3 goals x 3 situations x 2 questions x 2 label styles = 36 combinations
# Line 2: explore, stage 1, 4 cases per phase: 3 goals x 3 situations x 1 question x 2 label styles = 18 combinations
# Line 3: chain, stages 1 to 3, 5 cases per phase: rules_first, affordance, next, described_pre, whole situation
# Line 4: explore, stages 2 and 3, 4 cases per phase: rules_first x affordance, affordance_v2 x next x described_pre
# Line 5: chain as line 3 with affordance_v2 and the relevant context: the final setup of the script's docstring
.venv/bin/python tests/5.test_pick_place/test_pick_place.py --stages 1 --n 4 --goals goal procedure rules --situations minimal predicates full --questions next procedure --labels bare described
.venv/bin/python tests/5.test_pick_place/test_pick_place.py --stages 1 --n 4 --goals procedure rules rules_first --situations minimal predicates affordance --questions next --labels described described_pre
.venv/bin/python tests/5.test_pick_place/test_pick_place.py --mode chain --stages 1 2 3 --n 5 --goals rules_first --situations affordance --questions next --labels described_pre
.venv/bin/python tests/5.test_pick_place/test_pick_place.py --stages 2 3 --n 4 --goals rules_first --situations affordance affordance_v2 --questions next --labels described_pre
.venv/bin/python tests/5.test_pick_place/test_pick_place.py --mode chain --stages 1 2 3 --n 5 --goals rules_first --situations affordance_v2 --questions next --labels described_pre --chain-context relevant
```

## Outputs

Each run writes `test_pick_place_<timestamp>.log` next to the script: every case and answer with `p`, then per stage
the ranked combinations and accuracy per phase (explore) or per sub-question and phase, the "sent to the target
without the cube" count and the latency (chain). Logs are git-ignored; the commands above recreate them.

Accuracy per wording and phase, error kinds and latency: [Results](../../RESULTS.md).
