# Test 14: the round 3 and round 4 networks in the stage 13 closed loop

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 13](../13.test_rule_margin/README.md) · Experiment 5: [round 3](../../../5.router-confidence-network/4.training-round-3/README.md)
(current state), [round 4](../../../5.router-confidence-network/5.training-round-4/README.md) (GRU memory), label
specification [LABELS_v3.md](../../../5.router-confidence-network/4.training-round-3/LABELS_v3.md)

**Question.** Judging every router proposal in the stage 13 loop (step options 0.5 and 2 cm, wording `two_options`, rule
margin), do the intervention networks of experiment 5 (round 3: current state; round 4: a GRU over the recent steps)
catch the router's failures without false alarms on the runs it completes, first in shadow mode, then applied?

## Design

The loop is `rollout_loop.run_rollout` of experiment 5 (round 3), driven by the router with no perturbation: the code
that generated the training data, with a monitor attached.

| Mode | Who decides | Network |
|---|---|---|
| `shadow` | the router, every step | judges every proposal (score, validation-chosen threshold, decision, yaw); stored, never applied; the geometric yaw target fills the yaw slot on the approach actions, as in the training data |
| `apply` | the router, unless the network intervenes | at or above the threshold the step goes to the rule policy of the stage 13 geometry, a stand-in for the computed path; otherwise the router's proposal runs with the geometric yaw (`--yaw network`: the network's yaw output) |

The world-model planner (LeWM + CEM) is not connected in this test, so a flagged step is a rule stand-in step, not a
planner call; the adaptive reasoning system ([model-adaptive-world-model](../../../../model-adaptive-world-model/README.md))
connects the planner to this loop. The round 4 monitor keeps a rolling window of the last 16 observations and executed actions,
reset at the start and updated after every executed step whatever its source, as the training windows were built.

Scenes, none used by a training round: one cube on episodes 99 (the closed-loop episode of test 10), 101 and 102; two
cubes on 99 + 100 and 103 + 104 (101 to 104 come from the fresh final pool of round 3). The `summary.json` of a run
holds the outcome, steps, stable completion, interventions and the confusion of the decisions against the rule flag and
against the post-hoc outcome labels of the run (label specification v3.1, router continuation; in applied mode the
stand-in steps cut the evidence windows, so those labels are masked).

## Scripts

| File | Role |
|---|---|
| [closed_loop_r34.py](closed_loop_r34.py) | one run: `--setup 1` (one cube) or `2` (two cubes), `--run` (a training run), `--mode shadow` or `apply` |
| [run_stage14.sh](run_stage14.sh) | the chain for one training run: the 3 single-cube and 2 two-cube scenes, shadow then applied |
| [compare_runs.py](compare_runs.py) | one markdown table per setup from the `summary.json` of every run (standard library) |

## How to run

From this folder, in the venv of test 9. A training run of experiment 5 is needed, git-ignored and trained as the round
READMEs describe: round 3 (`4.training-round-3/train_runs/<stamp>_r3_seed<s>/`) or round 4
(`5.training-round-4/train_runs/<stamp>_r4_seed<s>/`). The expert records of episodes 99 to 104 come from experiment 5
(Setup section of the [experiment 5 README](../../../5.router-confidence-network/README.md)).

```bash
# Command Breakdown:
# bash run_stage14.sh <run> <tag> [shadow|apply|both]
#                                   -> run the chain script with bash: 3 single-cube and 2 two-cube scenes, shadow mode
#                                      then applied (default both); sets HF_HOME, HUGGINGFACE_HUB_CACHE and MUJOCO_GL
#                                      itself; logs to stage14_<tag>.log and stage14_<tag>.out
#   <run>                           -> the training run folder of experiment 5 to load (a round 3 run, then a round 4 run)
#   <tag>                           -> suffix of the run folder names, here r3 or r4
# python3 compare_runs.py           -> print the tables of every run (standard library only); --setup 1 or 2 for one
# Single run:
# export                                  -> set the variables below for every later command of this shell
#   HF_HOME, HUGGINGFACE_HUB_CACHE        -> the Hugging Face home ($HOME/.cache/huggingface) and its model cache
#                                            ($HOME/.cache/huggingface/hub), where OpenJev-4B is stored
#   MUJOCO_GL=egl                         -> off-screen MuJoCo rendering through EGL
# ../9.test_closed_loop/.venv/bin/python closed_loop_r34.py -> one run with the Python of the test 9 venv
#   --setup 1 --episode 99                -> one cube on episode 99 (--setup 2 --episode 99 --cube2-episode 100: two cubes)
#   --run <run>                           -> a round 3 or 4 training run folder (config.json, scaler.json, checkpoint_best.pt)
#   --mode shadow                         -> judge only (apply: intervene through the rule stand-in)
#   --tag r3                              -> suffix of the run folder name
#   --threshold F, --yaw network          -> optional: override the validation-chosen threshold of the run; in apply
#                                            mode, the network's yaw output instead of the geometric target
bash run_stage14.sh ../../../5.router-confidence-network/4.training-round-3/train_runs/<run> r3
bash run_stage14.sh ../../../5.router-confidence-network/5.training-round-4/train_runs/<run> r4
python3 compare_runs.py
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
../9.test_closed_loop/.venv/bin/python closed_loop_r34.py --setup 1 --episode 99 --run <run> --mode shadow --tag r3
```

## Outputs (git-ignored)

`1.classic_episode_setup/runs/<timestamp>_episode-<id>_<mode>_<tag>/` and
`2.extended_episode_setup/runs/<timestamp>_episodes-<a>-<b>_<mode>_<tag>/` hold the rollout JSON (one entry per visited
state with the network's judgement and the source of the executed action), the log and `summary.json`;
`stage14_<tag>.log` holds the start and exit code of every run, `stage14_<tag>.out` their combined output.

Results: [RESULTS.md](../../RESULTS.md).
