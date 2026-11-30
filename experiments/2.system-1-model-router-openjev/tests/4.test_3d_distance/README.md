# Test 4: 3-D moves, chains and obstacles

[Tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 3](../3.test_simple_use_case/README.md) · Next: [test 5](../5.test_pick_place/README.md)

Test 3 showed that OpenJev-4B reads simple relations but cannot plan a move. **Question of this test: given the
gripper and cube positions in centimeters, can the model pick the 5 cm move that brings the gripper closest to the
cube, and which state, question and option wording makes that work?** Stages 1 to 4 vary the number of axes and
their margin; stages 5 to 9 add diagonal moves, a chain of small sub-questions in place of one large question, axis
pairs and an obstacle. Test 5 reuses the chain inside a pick-and-place decision.

## Test design

Each case draws a gripper position (5 to 40 cm per axis) and an offset `d = cube - gripper` in whole centimeters.
The script computes the ground truth by trying every option: the 5 cm move that leaves the smallest Euclidean
distance (6 single-axis moves, or 18 with the 12 diagonals that move 5 cm along two axes at once), never in a
blocked direction; the step size is the largest of 5, 10 and 20 cm that does not go past the cube. Cases come from
`random.Random(seed × 100 + stage)`, so all wordings of a stage are scored on the same cases.

| Stage | Cases (offsets of 4 to 20 cm) | Questions per case |
|---|---|---|
| example | the original request: gripper (12, 18, 25), cube (17, 15, 29), best move +X | asked first, as a stage-3 case, unless `--no-example` is given |
| 1 to 4 | one, two (margin ≥ 3 cm) or three non-zero offsets (top margin ≥ 2 cm; stage 4: exactly 1 cm). Stage 10 (two offsets, margin exactly 1 cm) is in the code but was never run | the move among 6 single-axis options, once per wording combination; `dist` part: "Is the straight-line (Euclidean) distance between the gripper and the cube less than T cm?" with T at 0.6 and 1.6 times the distance |
| 5 | three offsets, the 2nd at least 3 cm above the 3rd (30 % with the 3rd at 0) | one move among the 18 options |
| 6 | as stage 3 (`--min-margin 1`: exactly 1 cm) | chain: (a) "Along which axis does the gripper have the most to move?" (X / Y / Z), (b) "Along the X axis, in which direction must the gripper move?", (c) "... Which step size brings it as close as possible to the cube without going past it?" (5 / 10 / 20 cm), asked on the chosen and on the smallest axis; baseline: the single 6-option question |
| 7 | one axis (25 %), two (25 %) or three (50 %) | chain with (a) among X, Y, Z, XY, XZ, YZ, then (b) and (c) per chosen axis; baseline: the 18-option question |
| 8 | as stage 3, plus an obstacle 5 cm from the gripper: on the best move (50 %), behind it (25 %) or on the 2nd axis (25 %) | optional yes/no check (a0) "Would moving the gripper in the +X direction hit the obstacle?", then the stage-6 chain; baseline: 6 options with the obstacle rule. A move counts as "into the obstacle" when its direction is exactly the blocked one (no geometric check) |
| 9 | as stage 7, plus an obstacle at 10 or 30 cm on a single or diagonal direction, on the best move in 60 % of the cases | (a0) on the best free move, (a) without the blocked set, (b), (c), and a final check when the assembled move differs from the checked one; baseline: 18 options with the obstacle rule. Cases whose two best allowed moves are less than 0.5 cm apart are skipped |

| Option | Values (default: all values for the first three rows, the first value listed otherwise) |
|---|---|
| `--states` | `json_example` (the JSON of the original request), `json_compact`, `text_positions` (positions as text), `text_both` (positions and "the cube is 5 cm toward +X, ..."), `text_offsets` (offsets only), `text_deltas` ("dX = +5 cm"), `text_gripper_from_cube`, `text_must_move` ("To reach the cube, the gripper must move 5 cm in the +X direction, 3 cm in the -Y direction, ..."), `text_must_move_sorted` (largest first), `text_must_move_list` (one entry per axis) |
| `--questions` | `euclid` (the original request: "Select the action that minimizes the Euclidean distance ..."), `euclid_most`, `closest`, `rule`, `largest` ("Which move goes in the direction where the gripper has the largest remaining distance to cover?"), `argmax` (a direction, no move), `most_to_move`, `biggest_listed`, `closer_largest`, `compare_numbers`, `user_largest_move`; for stage 5 `diag_euclid`, `diag_closest`, `diag_two_most` |
| `--labels` | `upper` (`MOVE_X_PLUS_5CM`, the original request), `short` (`+X`), `diag` (`short` plus the 12 diagonals such as `-X+Z`) |
| `--pair-question` | stages 7 and 9, wording of (a): `a1` "Along which axis or pair of axes ...?", `a2` "... one axis or two axes at once ...", `a3` adds "Use a pair whenever two axes both have something to move; use a single axis only if it is the only one." |
| `--obstacle-state`, `--obstacle-mode` | stage 8 obstacle sentence: `geom` (per-axis distances to the obstacle), `blocked` ("It blocks the +X direction: the gripper must not move in the +X direction."), `blocked_short`, `blocked_free`, `allowed_list` (stage 9 always uses the `blocked` form). Mode `direct` puts the rule in the axis question (`--obstacle-question` `o1`, `o2` or `o3`); `check` asks (a0) first, and the code removes the blocked axis from (a) on a "yes" |
| `--a0-wording`, `--rank-context` | stage 9: (a0) `plain` ("in the +Y+Z direction") or `exact` ("exactly along the +Y+Z diagonal"); `with_obstacle` gives the obstacle sentence to every call, `plain` leaves it out of (a), (b) and (c) |
| others | `--parts` `move dist` (stages 1 to 5); `--n` 10 cases per stage; `--seed` 0; `--min-accuracy` 80 (after each of stages 1 to 5, a best wording combination under it skips the harder stages, unless `--no-early-stop`); `--min-margin` 2 (stage 6); `--model` `shenjunhao/OpenJev-4B`; `--device` `cuda:0` |

## Script and how to run

[test_3d_distance.py](test_3d_distance.py) asks every question through `ask_openjev.ask()` of
[ask_openjev.py](../../ask_openjev.py) (execution mode `expanded`); run it from the experiment folder with the venv
of the [experiment README](../../README.md). All defaults mean 4 200 move questions per stage among 1 to 5, so the
commands restrict the wordings. In stages 6 to 9, `--questions`, `--labels` and `--parts` only reach the example.

```bash
# Command Breakdown:
# .venv/bin/python tests/4.test_3d_distance/test_3d_distance.py -> the test, run with the experiment venv's Python
#   --stages <list> = stages to run, in order; --n <N> = cases per stage
#   --states / --questions / --labels <keys> = wordings to combine (keys of the option table above)
#   --parts move = only the move question, no distance question; --no-example = skip the reference example
#   --no-early-stop = run every listed stage, even after a stage under --min-accuracy
#   --pair-question a3, --obstacle-state blocked, --obstacle-mode check, --a0-wording exact, --rank-context plain
#       = chain variants of stages 7 to 9 (option table above); without them the first variants run
# Line 1: stage 1, 10 cases: 5 state wordings x 3 questions x 2 label styles, move and distance questions
# Line 2: stages 2, 3 and 4, 20 cases each: text_must_move with largest and the reference euclid, short labels
# Lines 3 to 7: final configuration of stages 5 to 9, 20 or 40 cases: stage 5 with two "must move" states, the
#   three diag_* questions and the 18 diag options; stage 6 chain on the same two states; stage 7 pair chain on
#   text_must_move; stage 8 with the blocked sentence and the (a0) check; stage 9 with a3, exact and plain context
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 1 --n 10 --states json_example json_compact text_positions text_offsets text_both --questions euclid closest rule --labels upper short
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 2 3 4 --n 20 --states text_must_move --questions largest euclid --labels short --no-early-stop
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 5 --n 20 --states text_must_move text_must_move_sorted --questions diag_euclid diag_closest diag_two_most --labels diag --parts move --no-example
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 6 --n 40 --states text_must_move text_must_move_sorted --no-example
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 7 --n 40 --states text_must_move --no-example --pair-question a3
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 8 --n 40 --states text_must_move --no-example --obstacle-state blocked --obstacle-mode check
.venv/bin/python tests/4.test_3d_distance/test_3d_distance.py --stages 9 --n 40 --states text_must_move --no-example --pair-question a3 --a0-wording exact --rank-context plain
```

The script keeps only the last version of each stage, so a few intermediate configurations of the series (earlier
versions of step (c), stage 9 before its final check) cannot be rerun with it.

## Outputs

Each run writes `test_3d_distance_<timestamp>.log` next to the script: arguments, load and warm-up times, every case
with its ground truth, every answer with `p`, per-stage summaries (per wording, or per chain step with latency) and
the run latency (mean, median, p95). Logs are git-ignored; the commands above recreate them.

Accuracy per stage and wording, error kinds, confidence and latency: [Results](../../RESULTS.md).
