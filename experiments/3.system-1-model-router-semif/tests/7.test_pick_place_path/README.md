# Test 7: the OpenJev pick-and-place decisions, with SemIf

The same 60 movement cases as [test 7 of the OpenJev experiment](../../../2.system-1-model-router-openjev/tests/7.test_pick_place_path/README.md),
with the kept setup of that test (`--strategy code`, `--movement generic`): a next-action request, then one request with
seven movement questions (axes, then sign and step along each axis); moves with a small margin or a low confidence go to
a path computer (not run), the others are "kept". The question: is SemIf faster than OpenJev's `shared_prefix` mode
(733 ms per case), and does it give the same decisions? The script keeps the cases, texts, ground truth and log lines of
the OpenJev test; only `--execution-mode` changes: `direct` (nothing cached, like OpenJev's `expanded`), `shared` (the
state cached within one request, like OpenJev's `shared_prefix`), `goal_prefix` (SemIf's prompt unchanged, the goal
cached for the whole run) and `situation_last` (the evidence moved after the question and the options, cached too).

[All tests](../README.md) · [Experiment README](../../README.md) · Previous:
[test 4](../4.test_simple_use_case_wording_tuning/README.md) · Next: [test 8](../8.test_pick_place_path_wording_tuning/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (setup in the experiment README); run from the experiment folder
#   tests/7.test_pick_place_path/test_pick_place_path.py -> the test script; prints every case and the summary, and
#                                  writes test_pick_place_path_<timestamp>.log in its own folder
#   --n 30                       -> 30 cases per phase, so 60 movement cases with the default --phases
#   --strategy code              -> the code decides: margin rule first (default 2 cm), then the confidence level (0.5)
#   --movement generic           -> one movement request with the seven fixed questions
#   --execution-mode goal_prefix -> direct, shared, goal_prefix or situation_last (see above)
# python3 tests/7.test_pick_place_path/compare_with_openjev.py <SemIf log> -> compare that log with an OpenJev log case
#                                  by case: same cases, success rate per question, same answers, latency; no model loaded
#   --openjev <OpenJev log>      -> a log of OpenJev's test 7 on the same cases in shared_prefix mode; required, since
#                                  the default file of the script is not in the repository
.venv/bin/python tests/7.test_pick_place_path/test_pick_place_path.py --n 30 --strategy code --movement generic --execution-mode goal_prefix
python3 tests/7.test_pick_place_path/compare_with_openjev.py tests/7.test_pick_place_path/test_pick_place_path_<timestamp>.log --openjev <OpenJev log>
```

## Results and omitted logs

- **Faster**: 462 ms per case (1.6× faster than OpenJev's 733 ms) with the prompt unchanged (`goal_prefix`), 306 ms
  (2.4×) with the prompt reordered (`situation_last`); the next action takes 196 ms against 404 ms. Same GPU and
  quantization, but OpenJev ran on torch 2.14.1 and transformers 5.12.1, so part of the gap can come from the software.
- **Not usable for the movement questions**: the next action stays at 100 %, but the axes question falls from 100 % to
  34.6 %, and 2 of 16 kept moves are entirely right against 24 of 26. Of the 26 axes answers, 16 to 20 are a single
  axis, mostly `X` (the first option); 73 or 74 of the 78 step answers are `10 cm`, the middle option, at any distance.
- The goal cache barely changes the answers (240 of 242 the same as `direct`). The wording was tuned for OpenJev, so
  these results do not show that the model cannot answer with another prompt: test 8 rewords the questions.

The run logs are not in the repository; the scripts recreate them.
