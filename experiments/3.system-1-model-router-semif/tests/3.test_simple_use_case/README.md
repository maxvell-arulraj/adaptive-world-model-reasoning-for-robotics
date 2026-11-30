# Test 3: progressive use cases

The questions of [test 3 of the OpenJev experiment](../../../2.system-1-model-router-openjev/tests/3.test_simple_use_case/README.md),
asked to SemIf through `ask_semif.ask` in `direct` mode, to compare both models on simple robot states with a computed
ground truth. The script is the OpenJev one, with only the import, the options and the title changed. Its four sections
go from easy to hard: 0. non-spatial sanity questions, 1. 1-D distance (the grid of the
[Laya experiment](../../../1.system-1-model-router-laya/README.md)), 2. gripper, cube and target on a 1-D rail, 3. 3-D
pick-and-place states. SemIf has no `noul` (yes/no) or `score` type, so these are asked as choices between "Yes" and
"No" and between the ordered levels.

[All tests](../README.md) · [Experiment README](../../README.md) · Previous: [test 2](../2.test_engine_4bit/README.md) ·
Next: [test 4](../4.test_simple_use_case_wording_tuning/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (setup in the experiment README); run from the experiment folder
#   tests/3.test_simple_use_case/test_simple_use_case.py -> the test script; writes test_simple_use_case_<timestamp>.log
#                                                           in its own folder
# Optional: --sections 0 1 2 3 (sections to run, default all), --min-accuracy 70 (stop after a section below this
#   accuracy in %, default 70), --no-early-stop (run every section anyway), --execution-mode direct|serial (default
#   direct), --model <Hugging Face id or local folder>, --device <device> (default cuda)
.venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py
```

## Results and omitted logs

- Section 0, non-spatial sanity (12 questions): 100 %, like OpenJev. Section 1, 1-D distance (495 questions): 90.7 %
  against 93.3 % for OpenJev.
- Section 2, 1-D rail (312 questions): **53.5 %** against 69.9 % with OpenJev; this score, below 70 %, stops the run
  before section 3.
- On the rail, the direction to move reaches 87.5 % but the next action only 27.1 %; that question has no goal section
  or rules, unlike test 7, where the next action reaches 100 %.
- Mean latency: 94 ms in section 0, 98 ms in section 1, 140 ms in section 2.

The run log is not in the repository; the script recreates it.
