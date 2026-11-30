# Test 11: step options of 0.5, 1 and 2 cm

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 10](../10.test_confidence_network/README.md) · Loop under test: [test 9](../9.test_closed_loop/README.md)

**Question.** Test 9 offers the step sizes 1, 2, 5, 10 and 20 cm. One OGBench action unit moves the arm about 2.1 cm per
step, so 5, 10 and 20 cm all saturate at the same command: the answers differ, the motion does not. Do the options 0.5,
1 and 2 cm (commands of about 0.24, 0.48 and 0.95, none saturated) change completion, speed and precision in the
closed loop?

## Design

| Item | Test 9 | Test 11 |
|---|---|---|
| Step options | 1, 2, 5, 10, 20 cm | 0.5, 1, 2 cm |
| Commands | 0.48, 0.95, then 1.0 for 5, 10 and 20 cm | 0.24, 0.48, 0.95 |
| Distances in the movement sentence and the expected move | whole centimetres | nearest 0.5 cm (with whole centimetres, 0.5 cm could never be the right answer) |
| An axis has something to move | from 0.5 cm | from 0.25 cm |
| Setup 2 clearance lift | a horizontal step of 5 cm or more | 5 cm or more remaining on the axes of the move |

Unchanged: the goal, the situation text (whole centimetres), the next-action question, the phase rules, the action
mapping and the stop rules. The expected step stays the largest option that does not go past the remaining distance,
and the step question stays "Which step size brings it as close as possible without going past it?".

Scenes: setup 1 on episode 42 (the reference of test 9), episodes 51 to 54 (replay holdout) and episode 99 (the trap
of test 10); setup 2 on the five scenes of test 9. Each scene runs with the rule policy and with the router, with both
sets of options (`--ladder new`, or `--ladder stage9` for the options of test 9 as the paired baseline). The source
files of tests 8 and 9 are not edited: `step_options.py` applies the change in the running process.

## Scripts

| File | Role |
|---|---|
| [step_options.py](step_options.py) | the two sets of options and the run-time changes to the code of tests 8 and 9 |
| [closed_loop_steps.py](1.classic_episode_setup/closed_loop_steps.py) | runs `closed_loop.py` of test 9 setup 1 with the chosen options; other options as in `closed_loop.py` |
| [stack_two_cubes_steps.py](2.extended_episode_setup/stack_two_cubes_steps.py) | runs `stack_two_cubes.py` of test 9 setup 2 with the chosen options |
| [run_stage11.sh](run_stage11.sh) | every scene, both sets of options, rule policy then router; skips the runs that exist |
| [compare_runs.py](compare_runs.py) | the paired tables per setup, the totals and the step answers by remaining distance (standard library) |

## How to run

From this folder, in the venv of test 9. Episode 99 reads its expert records from experiment 5 (Setup section of the
[experiment 5 README](../../../5.router-confidence-network/README.md)).

```bash
# Command Breakdown:
# bash run_stage11.sh     -> run the chain script with bash: every scene with both sets of options, rule policy then
#                            router; a run that exists is skipped; logs to run_stage11.log and run_stage11.out
# python3 compare_runs.py -> print the tables of every run (standard library only)
bash run_stage11.sh
python3 compare_runs.py
```

```bash
# Command Breakdown:
# MUJOCO_GL=egl                                     -> set for each command only: off-screen MuJoCo rendering (EGL)
# ../9.test_closed_loop/.venv/bin/python            -> the Python interpreter of the test 9 venv (simulator and router)
# 1.classic_episode_setup/closed_loop_steps.py      -> one run of setup 1
#   --policy openjev                                -> the router drives the arm (rules: the rule policy, no model)
#   --episode 99                                    -> the episode to start from (default 42)
#   --ladder new                                    -> options 0.5, 1, 2 cm (default; stage9: 1, 2, 5, 10, 20 cm)
# 2.extended_episode_setup/stack_two_cubes_steps.py -> one run of setup 2, same options
#   --episode 42 --cube2-episode 43                 -> arm, cube 1 and target from the first episode; cube 2 from the second
# ../9.test_closed_loop/2.extended_episode_setup/replay_run.py <run>.json
#                                                   -> replay a setup 2 run without the model (<run>.json: the JSON in a
#                                                      run folder), lift the gripper clear and check the stack; writes
#                                                      <run>_replay.log and frames next to the JSON
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_steps.py --policy openjev --episode 99 --ladder new
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_steps.py --policy openjev --episode 42 --cube2-episode 43 --ladder new
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python ../9.test_closed_loop/2.extended_episode_setup/replay_run.py <run>.json
```

## Outputs (git-ignored)

- `1.classic_episode_setup/runs/ladder-<options>/<timestamp>_episode-<id>_<policy>/` and
  `2.extended_episode_setup/runs/ladder-<options>/<timestamp>_episodes-<a>-<b>_<policy>/`, with `<options>` set to
  `0.5-1-2` or `1-2-5-10-20`: the JSON, the log and, for the router runs with the new options, the frames.
- `run_stage11.log` (start and exit code of every run) and `run_stage11.out` (their combined output).

Results: [RESULTS.md](../../RESULTS.md).
