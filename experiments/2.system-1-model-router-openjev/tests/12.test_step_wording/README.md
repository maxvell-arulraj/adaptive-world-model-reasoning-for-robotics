# Test 12: wording of the step and axes questions

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 11](../11.test_step_options/README.md) · Loop under test: [test 9](../9.test_closed_loop/README.md)

**Question.** With the step options 0.5, 1 and 2 cm of test 11, two router answers stay weak: far from the goal it
answers 1 cm where 2 cm is expected, and with 0.5 cm left on one axis it drops that axis. Does a rewording of the two
questions concerned fix them in the closed loop of test 11?

## Variants

| Variant | Step question | Axes question |
|---|---|---|
| `none` | test 11 | test 11 (checks that this code path reproduces test 11) |
| `step` | new | test 11 |
| `axes` | test 11 | new |
| `both` | new | new |
| `distance` | new, with the distance left on the axis written into its first sentence | new |
| `two_options` | new, with the options 0.5 and 2 cm only: 0.5 cm under 2 cm left, 2 cm from 2 cm on | new |

The step question of test 11 asks "Which step size brings it as close as possible without going past it?". The new one
(distances are rounded to 0.5 cm, so "1 or 1.5 cm" covers every distance between the two other options):

> The gripper moves along the Y axis in one step toward the cube's position. Pick the largest step size that does not
> go past it. If the distance is larger than every option, pick the largest option.
> - 0.5 cm: move 0.5 cm along the axis, when less than 1 cm is left
> - 1 cm: move 1 cm along the axis, when 1 or 1.5 cm is left
> - 2 cm: move 2 cm along the axis, when 2 cm or more is left

The axes question gains three words (in bold):

> Along which axis or pair of axes does the gripper have the most to move to be above the cube? Use the pair whenever
> both axes have something to move**, even 0.5 cm**; use a single axis only if it is the only one.

Everything else (situation text, direction and next-action questions, option keys, decoding, scoring, stop rules, the
11 scenes) is as in test 11. `question_wording.py` installs the options of test 11, then the variant, at run time
without editing tests 8, 9 and 11; each run JSON gets a `question_wording` field. Test 13 builds on `two_options`.

## Scripts

| File | Role |
|---|---|
| [question_wording.py](question_wording.py) | the variants and the run-time change to the movement questions |
| [closed_loop_wording.py](1.classic_episode_setup/closed_loop_wording.py) | runs `closed_loop.py` of test 9 setup 1 with the options of test 11 and the wording of a variant |
| [stack_two_cubes_wording.py](2.extended_episode_setup/stack_two_cubes_wording.py) | the same for `stack_two_cubes.py` of test 9 setup 2 |
| [run_stage12.sh](run_stage12.sh) | every scene, rule policy then router, for the variants given (default `two_options`); after each router run of setup 2, the replay of test 9 checks the stack; skips the runs that exist |
| [compare_runs.py](compare_runs.py) | the tables of test 11 and test 12 side by side (standard library); reads the runs of test 11 too |

## How to run

From this folder, in the venv of test 9. `run_stage12.sh` points `HF_HOME` and `HUGGINGFACE_HUB_CACHE` to
`$HOME/.cache/huggingface`, where OpenJev-4B is cached; the single runs below export the same variables.

```bash
# Command Breakdown:
# bash run_stage12.sh two_options -> run the chain script with bash for the variant two_options (several variants in a
#                                    row: bash run_stage12.sh two_options both); rule policy then router on every
#                                    scene; logs to run_stage12.log and run_stage12.out
# python3 compare_runs.py         -> print the tables of test 11 and test 12 side by side (standard library only)
# Single runs:
# export                                  -> set the variables below for every later command of this shell
#   HF_HOME, HUGGINGFACE_HUB_CACHE        -> the Hugging Face home ($HOME/.cache/huggingface) and its model cache
#                                            ($HOME/.cache/huggingface/hub), where OpenJev-4B is stored
#   MUJOCO_GL=egl                         -> off-screen MuJoCo rendering through EGL
# ../9.test_closed_loop/.venv/bin/python  -> the Python interpreter of the test 9 venv (simulator and router)
# 1.classic_episode_setup/closed_loop_wording.py -> one run of setup 1
#   --variant both                        -> wording: none, step, axes, both, distance or two_options (default both)
#   --episode 42                          -> the episode to start from (default 42)
#   --policy openjev                      -> the router drives the arm (rules: the rule policy)
#   --no-images                           -> skip the frames
# 2.extended_episode_setup/stack_two_cubes_wording.py -> one run of setup 2, same options
#   --episode 42 --cube2-episode 43       -> arm, cube 1 and target from the first episode; cube 2 from the second
bash run_stage12.sh two_options
python3 compare_runs.py
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_wording.py --variant both --episode 42 --policy openjev --no-images
../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_wording.py --variant two_options --episode 42 --cube2-episode 43 --policy openjev
```

## Outputs (git-ignored)

`1.classic_episode_setup/runs/wording-<variant>/<timestamp>_episode-<id>_<policy>/` and
`2.extended_episode_setup/runs/wording-<variant>/<timestamp>_episodes-<a>-<b>_<policy>/` hold the JSON (with the
`question_wording` field), the log and, for the router runs, the frames, plus the replay log and frames of test 9 next to
each setup 2 router run; `run_stage12.log` holds the start and exit code of every run, `run_stage12.out` their output.

Results: [RESULTS.md](../../RESULTS.md).
