# Test 13: a margin at the edge of "high"

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 12](../12.test_step_wording/README.md) · Loop under test: [test 9](../9.test_closed_loop/README.md)

**Question.** The rules are the ground truth of the confidence network of experiment 5: every "the router is wrong"
label is measured against them. With the cube held, they say "lift the cube" below 10 cm and "move above the target"
from 10 cm. In test 12 the lift aims at exactly 10 cm, and every sideways move with the cube held lowers the arm by
about 0.1 cm (the up/down number of the command is 0, but the loaded arm does not hold its height exactly), so the
label flips on a sag that changes nothing for the task. Does a margin around that line remove the flips in the loop of
test 12 (step options 0.5 and 2 cm, wording `two_options`)?

## Design

| Part | Change | Who decides it |
|---|---|---|
| 1, `lift` | the lift aims at 12 cm instead of 10 cm; "high" still starts at 10 cm | the rules (the distance in the lift question) |
| 2, `hold` | during "move above the target" with the cube held, the up/down number of the command is a correction toward 12 cm instead of 0 | the code, like the gripper command |

- **Part 1.** The lift question becomes "To reach the high position, the gripper must move 12 − height cm in the +Z
  direction". Below 10 cm that distance is always more than 2 cm, so the expected lift step is always 2 cm. "High" is
  the height state of the perception (`gripper_height_low` = 0.10 m), which is not changed.
- **Part 2.** Part 1 alone can still end just above 10 cm, since a 2 cm lift command with the cube held raises the arm
  by less than 2 cm. Each carry step, the code sets the up/down number to (12 − height) / 2.1, clipped to ±1. The
  router's questions do not change and it is not scored on this number; the rule policy gets the same correction.
- The label still depends only on the current state: "lift" means clearly too low, "carry" means high enough, and the
  carry runs near 12 cm. The descent band of "above the target" (2 cm, the trap of episode 99 in test 10) is another
  line without margin, not covered here.

Tests 11 to 13 together form the "stage 13" loop (step options, wording, margin) that
[rollout_loop.py](../../../5.router-confidence-network/4.training-round-3/rollout_loop.py) of experiment 5 installs
for its rollouts, and that test 14 and the adaptive reasoning system (`model-adaptive-world-model`) run. The source files of
tests 8, 9, 11 and 12 are not edited: `rule_margin.py` installs test 12 (`two_options`), then the margin, in the running
process; each run JSON gets a `rule_margin` field next to the `question_wording` field of test 12.

## Scripts

| File | Role |
|---|---|
| [rule_margin.py](rule_margin.py) | the two parts of the margin and the run-time changes to the code of tests 8 and 9 |
| [closed_loop_margin.py](1.classic_episode_setup/closed_loop_margin.py) | runs `closed_loop.py` of test 9 setup 1 with test 12 (`two_options`) and the margin parts of `--parts` |
| [stack_two_cubes_margin.py](2.extended_episode_setup/stack_two_cubes_margin.py) | the same for `stack_two_cubes.py` of test 9 setup 2 |
| [flip_check.py](flip_check.py) | per run JSON (any test from 9 on): lift steps, label flips from "move above the target" back to "lift the cube", lowest and highest carry height (standard library) |

## How to run

From this folder, in the venv of test 9, with the Hugging Face cache that holds OpenJev-4B (as in test 12).

```bash
# Command Breakdown:
# export                                  -> set the variables below for every later command of this shell
#   HF_HOME, HUGGINGFACE_HUB_CACHE        -> the Hugging Face home ($HOME/.cache/huggingface) and its model cache
#                                            ($HOME/.cache/huggingface/hub), where OpenJev-4B is stored
#   MUJOCO_GL=egl                         -> off-screen MuJoCo rendering through EGL
# ../9.test_closed_loop/.venv/bin/python  -> the Python interpreter of the test 9 venv (simulator and router)
# 1.classic_episode_setup/closed_loop_margin.py -> one run of setup 1
#   --parts both                          -> margin parts: lift, hold or both (default both)
#   --episode 99                          -> the episode to start from (default 42)
#   --policy rules                        -> the rule policy drives (openjev: the router)
#   --no-images                           -> skip the frames
# 2.extended_episode_setup/stack_two_cubes_margin.py -> one run of setup 2, same options
#   --episode 42 --cube2-episode 43       -> arm, cube 1 and target from the first episode; cube 2 from the second
# python3 flip_check.py <run>.json ...    -> print the flip table of the run JSON files given; <run> is the name of a
#                                            run folder, which holds <run>.json (standard library only)
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_margin.py --parts both --episode 99 --policy rules --no-images
../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_margin.py --episode 42 --cube2-episode 43 --policy openjev
python3 flip_check.py 1.classic_episode_setup/runs/margin-both/<run>/<run>.json
```

## Outputs (git-ignored)

`1.classic_episode_setup/runs/margin-<parts>/<timestamp>_episode-<id>_<policy>/` and
`2.extended_episode_setup/runs/margin-<parts>/<timestamp>_episodes-<a>-<b>_<policy>/`: the JSON (with the
`rule_margin` field), the log and the frames. `flip_check.py` only prints to the terminal.

Results: [RESULTS.md](../../RESULTS.md).
