# Test 8: rewording test 7 for SemIf

Test 7 asked SemIf the movement questions as they were tuned for OpenJev, and only 2 of its 16 kept moves were entirely
right. This test rewords the axes, sign and step questions for SemIf, each still one fixed text with the same options
for all the cases: conditions in the options of the axes question (`XY`: "when the X and Y displacements are the two
largest"), and sign and step questions that ask the model to read a value rather than decide ("What is the sign of the
displacement along the X axis toward the cube?"). A sweep picks one wording per question on the moves of test 7 (seed
0); test 7 then reruns with the kept wordings on its 60 cases and on 120 fresh cases (seed 1), which OpenJev also runs.

[All tests](../README.md) · [Experiment README](../../README.md) · Previous: [test 7](../7.test_pick_place_path/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python <script> -> run a script with the venv's Python (setup in the experiment README), from the
#                              experiment folder; each script writes <script name>_<timestamp>.log in its own folder
#   tests/8.test_pick_place_path_wording_tuning/test_wording_tuning_path.py -> the sweep of the wordings
#   --styles sorted              -> optional, only these state styles (default all three: sorted, fixed_order, axis_values)
#   tests/7.test_pick_place_path/test_pick_place_path.py -> the full run of test 7 with the kept wordings
#   --n 60 --seed 1              -> 60 cases per phase drawn with seed 1: the 120 fresh cases (--n 30 and the default
#                                  seed 0 give the 60 cases of test 7)
#   --strategy code --movement generic -> as in test 7: margin rule, then confidence level; one movement request
#   --execution-mode goal_prefix -> the goal and the fixed start of the movement state are cached once
#   --wording-axes conditions --wording-sign read --wording-step number -> the kept wordings of the three questions
#   --state-style sorted         -> how the displacement is written: sorted (as in test 7), fixed_order or axis_values
# python3 tests/7.test_pick_place_path/compare_with_openjev.py <SemIf log> -> compare both logs case by case, no model
#   --openjev <OpenJev log>      -> OpenJev's test 7 log on the same cases (--n 60 --seed 1, shared_prefix mode)
.venv/bin/python tests/8.test_pick_place_path_wording_tuning/test_wording_tuning_path.py --styles sorted
.venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 60 --seed 1 --strategy code --movement generic --execution-mode goal_prefix --wording-axes conditions --wording-sign read --wording-step number --state-style sorted
python3 tests/7.test_pick_place_path/compare_with_openjev.py tests/7.test_pick_place_path/test_pick_place_path_<timestamp>.log --openjev <OpenJev log>
```

## Results and omitted logs

- On the 120 fresh cases, against OpenJev's `shared_prefix`: next action 100 % for both, in 199 ms against 408 ms;
  axes 78.8 % against 100 %, the main gap.
- 22 of 29 kept moves are entirely right (75.9 %) against 47 of 50 (94.0 %), and 94.2 % of the cases execute no wrong
  move against 97.5 %. SemIf sends more moves to the path computer (76 % against 58 %) and takes 511 ms per case
  against 742 ms.
- Conditions in the options remove the single-axis answers (from 16 of 26 to none), and asking the model to read
  rather than to decide fixes the sign (about 99 %) and the step.
- OpenJev stays the more reliable choice for the movement questions, SemIf the faster and equal one for the next action.

The run logs are not in the repository; the scripts recreate them.
