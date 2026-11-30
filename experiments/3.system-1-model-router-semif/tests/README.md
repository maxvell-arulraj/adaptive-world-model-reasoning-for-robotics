# Tests of the SemIf experiment

Six tests compare SemIf with OpenJev-4B on the same decisions. Tests 1, 2, 3 and 7 carry the numbers of the
[OpenJev experiment's tests](../../2.system-1-model-router-openjev/tests/README.md) and ask the same questions; tests 4
and 8 reword the questions of tests 3 and 7 for SemIf, since those were tuned for OpenJev. Tests 4 to 6 of the OpenJev
experiment are not ported.

| # | Test | What it checks |
|---|---|---|
| 1 | [Model in 4-bit](1.test_load_4bit/README.md) | fit on the 8 GB GPU, forward pass, logits and answer letters |
| 2 | [Scorers](2.test_engine_4bit/README.md) | SemIf's three paths, and the goal cache of `goal_prefix.py` against them |
| 3 | [Progressive use cases](3.test_simple_use_case/README.md) | the simple robot-state questions of OpenJev's test 3 |
| 4 | [Rewording of test 3](4.test_simple_use_case_wording_tuning/README.md) | those questions reworded for SemIf, checked on hold-out cases |
| 7 | [Pick-and-place decisions](7.test_pick_place_path/README.md) | the 60 cases of OpenJev's test 7: success rate and latency |
| 8 | [Rewording of test 7](8.test_pick_place_path_wording_tuning/README.md) | the movement questions reworded for SemIf, against OpenJev on fresh cases |

How to run: every script runs from the experiment folder with the venv of the [experiment README](../README.md); each
test README gives its command and options.

## Results and omitted logs

- Tests 1 and 2: the 4-bit model fits (2.9 GiB of weights, 3.5 GB in use, 81 ms for 25 tokens), and the goal cache
  keeps SemIf's exact prompt and answers (gap 0.00001).
- Test 3: 100 %, 90.7 %, then 53.5 % on the rail (OpenJev: 100 %, 93.3 %, 69.9 %). Test 4, on hold-out cases: rail
  62.6 → 76.9 % reworded and 86.3 % with computed distances; 3-D 51.4 → 78.6 %.
- Test 7: 1.6× to 2.4× faster than OpenJev's `shared_prefix`, next action 100 %, but axes 35 % against 100 %.
- Test 8, on fresh moves: axes 78.8 %; 22 of 29 kept moves entirely right against 47 of 50 for OpenJev; 511 ms per case
  against 742 ms.

The run logs are not in the repository; each script recreates its log in its own folder.
