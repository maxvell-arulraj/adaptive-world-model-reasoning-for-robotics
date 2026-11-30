# Test 10: the confidence network in the closed loop

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 9](../9.test_closed_loop/README.md) · The network: [experiment 5](../../../5.router-confidence-network/README.md),
[round 1](../../../5.router-confidence-network/2.training-round-1/README.md), [round 2](../../../5.router-confidence-network/3.training-round-2/README.md)

**Question.** Inside the closed loop of test 9, does the confidence network of experiment 5 (rounds 1 and 2) flag the
router's wrong decisions, and does its yaw head align the gripper with the cube, on episodes that no training round saw
(one cube: episode 99; two cubes: episodes 99 and 100)?

## Design

At every step the network reads the numbers of the situation text and the router's answers, and gives the probability
that the router's decision is wrong and a yaw command for the approach of the empty gripper. It runs on the CPU
(`confidence_net.Predictor` of experiment 5, loaded from a training run folder with `config.json`, `scaler.json`,
`checkpoint_best.pt`), with the feature code of training.

| Policy | Who decides | Network |
|---|---|---|
| `rules` | the test 8 rules, as in test 9 | not loaded |
| `openjev` | the router, as in test 9 | with `--run`: shadow mode, every judgement logged, never applied |
| `openjev_net` | the router, judged at every step | at or above the threshold (the run's own, 0.5 for rounds 1 and 2) the step is escalated: the rule policy stands in for the computed path, not connected in this test, with the geometric yaw target; otherwise the router's answer is applied with the yaw head's output |

Yaw commands apply on the approach actions ("move above the cube", "lower the gripper onto the cube"), where
`--yaw geometric` gives `rules` and `openjev` the geometric yaw target (the cube's symmetric yaw offset over the measured
gain of 3.33 degrees per unit per step, clipped to [−1, 1]): this separates the effect of a yaw command from that of the
flag. Every run scores the router's answers against the rules with the labels of experiment 5 (option A: next action
wrong, axes or sign wrong, overshoot), so its summary holds the confusion of "router wrong per the rules" against
"escalated". Stop rules as in test 9.

## Scripts

| File | Role |
|---|---|
| [net_policy.py](net_policy.py) | `NetPolicy`: loads a training run and judges one step; run-time labels; run summary |
| [closed_loop_net.py](1.classic_episode_setup/closed_loop_net.py) | the loop of test 9 setup 1 with the three policies (episode 99 by default) |
| [stack_two_cubes_net.py](2.extended_episode_setup/stack_two_cubes_net.py) | the two-cube loop of test 9 setup 2 with the same policies (episodes 99 and 100 by default) |
| [run_stage10.sh](run_stage10.sh) | the chain for one training run: `openjev_net` on setup 1 then setup 2; with `plain`, also the two router-alone baselines per setup |
| [compare_runs.py](compare_runs.py) | one markdown table per setup from the summaries of every run (standard library) |

## How to run

From this folder, in the venv of test 9. A training run of experiment 5 is needed, git-ignored and trained as the round
READMEs describe: round 1 (`2.training-round-1/runs/<stamp>_v1/`) or round 2 (`3.training-round-2/train_runs/<stamp>_v2/`).
Episodes 99 and 100 read their expert records from experiment 5 (Setup section of its README).

```bash
# Command Breakdown:
# bash run_stage10.sh <run> <tag> [plain]
#                         -> run the chain script with bash: setup 1 (episode 99) then setup 2 (episodes 99 + 100), each
#                            with openjev_net; logs to stage10_<tag>.log and stage10_<tag>.out
#   <run>                 -> the training run folder of experiment 5 to load; <stamp> is the time stamp in its name
#   <tag>                 -> suffix of the run folder names, here v1 (round 1) or v2 (round 2)
#   plain                 -> optional: also the router-alone baselines (openjev in shadow mode, openjev + geometric yaw)
# python3 compare_runs.py -> print the tables of every run (standard library only); --setup 1 or 2 for one setup
# Single runs:
# MUJOCO_GL=egl                     -> set for each command only: off-screen MuJoCo rendering through EGL
# ../9.test_closed_loop/.venv/bin/python
#                                   -> the Python interpreter of the test 9 venv (simulator and router)
# 1.classic_episode_setup/closed_loop_net.py
#                                   -> one run of setup 1 (episode 99 by default; --episode N for another)
#   --policy openjev_net            -> the router judged by the network (also: openjev, rules)
#   --run <run>                     -> the training run folder to load (required for openjev_net; shadow mode for openjev)
#   --yaw geometric                 -> optional (rules and openjev): the geometric yaw target on the approach actions
#   --tag v2                        -> suffix of the run folder name
#   --threshold F, --no-images      -> optional: escalation threshold instead of the run's own; skip the frames
# 2.extended_episode_setup/stack_two_cubes_net.py
#                                   -> one run of setup 2, same options; --episode and --cube2-episode (default 99, 100)
bash run_stage10.sh ../../../5.router-confidence-network/2.training-round-1/runs/<stamp>_v1 v1 plain
bash run_stage10.sh ../../../5.router-confidence-network/3.training-round-2/train_runs/<stamp>_v2 v2
python3 compare_runs.py
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_net.py --policy openjev_net --run <run> --tag v2
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_net.py --policy openjev --run <run> --yaw geometric --tag v1
```

## Outputs (git-ignored)

`1.classic_episode_setup/runs/<timestamp>_episode-99_<policy>[_yaw][_<tag>]/` and
`2.extended_episode_setup/runs/<timestamp>_episodes-99-100_<policy>[_yaw][_<tag>]/`: the JSON (per visited state: the
perception dict, the router's view and answers, the network's judgement, the action and its source), the log and the
frames. `stage10_<tag>.log`: start and exit code of every run of the chain; `stage10_<tag>.out`: their output.

Results: [RESULTS.md](../../RESULTS.md).
