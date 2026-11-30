# Test 7: escalation to the path computer when the move is unclear

Tests 4 and 6 showed that the pair question (along which two axes the gripper should move) becomes unreliable when
the gap between the 2nd and 3rd largest offsets, the **pair margin**, is under 2 cm. This test asks who should hand
those close calls to the path computer (LeWorldModel + CEM): the model itself, through a 7th option of the axes
question (strategy A), or the code, from the margin it computes and from the confidence of the model's answer
(strategy B). The setup kept at the end is then timed in OpenJev's `expanded` and `shared_prefix` execution modes,
with an adaptive and a fixed movement request.

[Results](../../RESULTS.md) · [Tests](../README.md) · Previous: [test 6](../6.test_pick_place_diag/README.md) ·
Next: [test 8](../8.test_episode_replay/README.md)

## Test design

Each case goes through the router chain of test 6 without its situation gate (every situation here is clear):

1. **Request 1, next action.** The goal with the ordered rules of tests 5 and 6, the current situation with the
   finger state written as what it allows and the offsets as "must move" sentences, and "What should the robot do
   next?" with six described actions.
2. **Movement state.** For a move, the code writes the displacement toward the object the answer names, largest
   first: "3-D Cartesian axes X, Y, Z, centimeters. To reach the cube, the gripper must move 19 cm in the +Y
   direction, 11 cm in the -Z direction, 10 cm in the -X direction." With `--state-flag`, an unclear move adds "Two
   of these displacements are within 2 cm of each other."
3. **Axes question** of test 6 (X, Y, Z, XY, XZ, YZ, plus the path computer in strategy A), then per chosen axis a
   **sign** question (+ or -) and a **step** question ("Which step size brings it as close as possible to the cube
   without going past it?", 5, 10 or 20 cm).

- **Cases.** `--n` cases for each phase of `--phases`, by default the two movement phases `open_far` (move toward the
  cube) and `holding_far` (move toward the target). Each displacement has three non-zero axes of 4 to 20 cm with a
  random sign; with probability `--close-share` (default 0.5) it is redrawn until its pair margin is below 2 cm,
  otherwise until it is 2 cm or more. Seed 0 with the defaults gives the same 60 moves in every run, 30 unclear and
  30 clear.
- **Ground truth.** Next action: fixed by the phase. Unclear move (pair margin < 2 cm): the path computer is the
  expected answer. Axes: the pair with the largest sum of absolute offsets, each tied pair accepted. Sign: the sign of
  the offset. Step: the largest of 5, 10 and 20 cm that does not go past the remaining distance.

| `--strategy` | Path computer called when | Axes options |
|---|---|---|
| `option` (A) | the model selects the 7th option, "call the path computer for a refined calculation". `--path-wording` sets its rule: `a1` adds "If it is not clear which pair has the most to move, call the path computer instead." to the question, `a2` adds "If two of the displacements differ by less than 2 cm, call the path computer instead of choosing a pair.", `a3` keeps the rule in the option description only | 7 |
| `threshold` (B, default) | never during the run; the summary sweeps a confidence level from 0.4 to 0.8 on the recorded top probability of the axes answer | 6 |
| `code` (B, kept) | the pair margin is at most `--margin-rule` cm (default 2; no question is asked), or else the top probability of the axes answer is below `--threshold` (default 0.5) | 6 |

- **Movement request** (`--movement`): `adaptive` (default) asks the axes, then the sign and the step of each chosen
  axis (5 calls for a pair); `generic` sends one request with 7 fixed questions (axes, then sign and step for X, Y and
  Z), and the code keeps the answers of the chosen axes, so the request no longer depends on the axes answer.
- **Execution** (`--execution-mode`): `expanded` (default, the upstream reference path) or `shared_prefix`, where
  OpenJev encodes the state once and reuses its cache for every question and option.
- **Summary.** Next-action accuracy per phase; sign and step accuracy over every axis asked; "decision safe" (the
  right pair, or the path computer on an unclear move; a clear move sent to the path computer counts as not safe);
  path-computer rates on unclear and clear moves; the confidence sweep; pair accuracy by margin; mean and median
  latency per question. Sign and step latencies are summed per case over the chosen axes, and a move sent by the
  margin rule counts request 1 only.

## How to run

The script is [test_pick_place_path.py](test_pick_place_path.py). It needs the experiment venv with the 4-bit patch
and the OpenJev install of the [experiment README](../../README.md) and a CUDA GPU; the model is read from the Hugging
Face cache.

```bash
# Command Breakdown:
# .venv/bin/python                 -> the Python of the experiment venv; every line runs from the experiment folder
# tests/7.test_pick_place_path/test_pick_place_path.py
#                                  -> loads the 4-bit engine, generates the cases, asks the questions, prints each case
#                                     and the summary, and writes test_pick_place_path_<timestamp>.log in the test folder
#   --n 30                         -> 30 cases per phase, so 60 movement cases with the default --phases
#   --strategy code                -> the code decides: margin rule first, then the confidence level
#   --margin-rule 2                -> send the move to the path computer when the pair margin is 2 cm or less
#   --threshold 0.5                -> otherwise send it when the top probability of the axes answer is below 0.5
#   --execution-mode shared_prefix -> OpenJev encodes the state once per request and reuses its cache
#   --movement generic             -> one movement request with the seven fixed questions
#   --strategy threshold           -> second line: the plain 6-option axes question; the summary sweeps the level
#   --strategy option --path-wording a2 --state-flag
#                                  -> third line: the 7th option with rule a2, and the state sentence on unclear moves
# Other options: --seed (default 0), --phases, --close-share, --model (default shenjunhao/OpenJev-4B, or a local
# artifact folder) and --device (default cuda:0).
.venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy code --margin-rule 2 --threshold 0.5 --execution-mode shared_prefix --movement generic
.venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy threshold
.venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy option --path-wording a2 --state-flag
```

## Outputs

`test_pick_place_path_<timestamp>.log` in this folder (git-ignored): the options, the engine load and warm-up, every
case with its offsets, margins and answers (the full state of the first two cases), then the summary described
above, the flagged issues and the list of wrong answers.
