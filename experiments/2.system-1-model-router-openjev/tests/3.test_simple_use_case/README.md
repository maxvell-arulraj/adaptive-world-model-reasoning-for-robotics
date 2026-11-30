# Test 3: progressive use cases, from non-spatial questions to 3-D states

[Tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 2](../2.test_engine_4bit/README.md) · Next: [test 4](../4.test_3d_distance/README.md)

Tests 1 and 2 show that the 4-bit engine loads and answers. **Question of this test: what can OpenJev-4B judge about
a robot state**, from non-spatial sanity questions up to 3-D pick-and-place states? The questions split into
*perception* questions (distances, directions, relations between objects) and *planning* questions (the next
action); the split decides how the router can use the model.

## Test design

959 questions in four sections of increasing difficulty, each with a ground truth computed by the script:

| Section | n | States | Questions |
|---|---|---|---|
| 0. Non-spatial | 12 | one-line facts: the upstream customer-support routing example, a red traffic light, "Tom had 3 apples and ate one", `x = 3`, ... | 7 `choice` and 5 `noul` (yes / no) questions that check the request format before any spatial question |
| 1. 1-D distance | 495 | gripper straight above the cube at *h* = 2 to 50 cm, five phrasings: `readme`, `short`, `distance`, `numeric` ("gripper_to_cube_distance_cm = 10"), `meters` ("The gripper is 0.1 m above the cube.") | thresholds *T* = 11 and 20 cm: `noul` "within *T* cm?", "less than *T* cm away?", "can it grasp (closer than *T* cm)?", "more than *T* cm away?"; `choice` near / far; `score` over five half-open bins (0-5, 5-10, 10-20, 20-40, more than 40 cm) |
| 2. 1-D rail | 312 | gripper, cube and target on a 100 cm rail, as `text` or `json`; "at the same place" means within 2 cm | perception: direction to the cube (left / right / stay), which object is closer (`choice` and `noul`); planning: next action among move toward the cube, grasp, move toward the target, release |
| 3. 3-D states | 140 | 14 states over the phases of an episode, in world coordinates (meters, z up, table at z = 0.02) with the conventions of the perception JSON, as `text` or `json` | perception: horizontal direction of the cube (9 options), "directly above (within 1 cm)?", "cube placed on the target?"; planning: next move (`move_xy`, `move_down`, `move_up`, `hold_position`) and finger command (close, open, neutral), both from the script's expert policy `expert_move` |

Section 1 reuses the grid of the Laya experiment ([experiment 1](../../../1.system-1-model-router-laya/README.md)), so
the two models can be compared on the same questions. The grid holds edge cases that are ambiguous by construction:
*h* = *T* = 20 cm, and heights on a bin boundary (5, 10, 20 cm).

Every question is one `ask_openjev.ask(engine, state, question, options, qtype)` call: one `predict` of the 4-bit
engine (NF4 backbone + fp32 decision head through `patch_openjev()`, execution mode `expanded`), timed end to end.
An answer is right when the selected option equals the expected one; `p` is the probability the model gives to the
option it selects. After each section, an accuracy under `--min-accuracy` skips the harder sections unless
`--no-early-stop` is given.

## Script and how to run

[test_simple_use_case.py](test_simple_use_case.py) builds the sections and their ground truths, loads the engine
through `ask_openjev.load_engine()` of [ask_openjev.py](../../ask_openjev.py), warms it up with one question, asks
every question and prints the summaries. Run it from the experiment folder with the venv and the OpenJev install of
the [experiment README](../../README.md), once tests 1 and 2 pass.

```bash
# Command Breakdown:
# .venv/bin/python      -> the Python of the experiment venv (no activation needed with the full path)
# tests/3.test_simple_use_case/test_simple_use_case.py
#                       -> the test script: load the engine, warm it up, ask the questions of the selected
#                          sections, print and log every answer, then the summaries
# Line 1, no option     -> all four sections, in the order 0 1 2 3, with the early-stop gate at 70 %
# Line 2, --sections 0  -> section 0 only: a quick check of the script and the engine
# Line 3, --sections 3  -> section 3 only, whatever the accuracy of the earlier sections
.venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py
.venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py --sections 0
.venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py --sections 3
```

| Option | Default | Meaning |
|---|---|---|
| `--sections` | `0 1 2 3` | sections to run, any subset, in the order given |
| `--min-accuracy` | `70.0` | after a section under this accuracy (%), the remaining sections are skipped |
| `--no-early-stop` | off | disables the gate |
| `--model` | `shenjunhao/OpenJev-4B` | Hugging Face id in the local cache, or a local artifact folder |
| `--device` | `cuda:0` | GPU of the engine |
| `--execution-mode` | `expanded` | upstream execution path: `expanded`, `shared_prefix` or `auto` |

## Outputs

Each run writes `test_simple_use_case_<timestamp>.log` next to the script: load and warm-up times, then for every
question the state, the question, the expected and selected options, `p`, the top four probabilities and the time,
then a summary per section and variant (accuracy, mean `p`) and the latency per section (mean, median, p95). Logs
are git-ignored; the commands above recreate them.

Accuracy per section and question type, error kinds and latency: [Results](../../RESULTS.md).
