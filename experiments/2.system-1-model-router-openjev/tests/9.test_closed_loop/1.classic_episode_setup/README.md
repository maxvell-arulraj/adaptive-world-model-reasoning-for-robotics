# Test 9, setup 1: classic episode setup

[Test 9 overview](../README.md) · [All tests](../../README.md) · [Experiment README](../../../README.md) ·
[Results](../../../RESULTS.md) · Next: [setup 2](../2.extended_episode_setup/README.md)

**Question.** Started from the stored state of step 0 of cycle 1 of a dataset episode (episode 42 by default), does
the router pick the cube up and place it on the target when its answers drive the simulator, and how does its
trajectory compare with the expert's?

## Design

1. **Simulator check** (no model): reset to the stored MuJoCo state (`qpos`, `qvel`, actuator targets, target
   position), free and one-step replay of the expert actions, calibration of the displacement per action unit, and
   rendering with the `front_pixels` camera against the stored frames.
2. **The loop.** `compute_ob_info()` of the env gives the named fields of the dataset, so `build_state` runs
   unchanged; the test 8 rules give the finger state, the phase label (the reference the answer is scored against),
   the expected move and the situation text; the policy answers; the answers become one OGBench action.
3. **Policies.** `openjev`: the design kept in test 8 (flat nine options, then the movement questions: axes, signs,
   step sizes). `rules`: the phase label and the expected move themselves, no model, the upper bound of the action
   mapping and of the stop rules.

**Action mapping.** The action is `[dx, dy, dz, dyaw, gripper]` in [−1, 1]; yaw is never commanded.

| Answer | Action |
|---|---|
| move of s cm along an axis | component ± s / 2.1, clipped to [−1, 1] (2.1 cm per action unit, from the calibration; `--cm-per-unit`) |
| close the gripper on the cube | gripper +1, no motion |
| open the gripper, release the cube | gripper −1, no motion |
| any move while holding / while empty | gripper +1 kept (the squeeze) / gripper −0.3 (the fingers stay open) |
| nothing, the task is finished | all zeros |

On a horizontal move the axes answer selects X, Y or both, with a sign and a step per selected axis; on a vertical
move the step answer gives the size and the phase gives the sign.

**Stop rules.** `finished` (cube on the target, fingers fully open), `step_cap` (3 times the expert cycle), `stalled`
(12 steps with the same situation text), `router_finished` (3 consecutive "finished" answers against the rules). A
dropped cube is not a stop: the state reads as an empty gripper away from the cube and the loop tries again.

**Two rules of test 8 were set by this setup:** the close needs the cube within 1 cm on every axis (the expert's
tolerance), and fingers that open away from the target read "open the gripper", with a sentence that names no cube
position (`OPENING_EMPTY_TEXT` in test 8).

## Scripts

| File | Role |
|---|---|
| [check_simulator.py](check_simulator.py) | the simulator check, no model |
| [closed_loop.py](closed_loop.py) | one closed-loop run, `--policy rules` or `openjev` |

Shared code, not forked: `build_state` of
[episode_to_perception.py](../../../../4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py),
the rules, goal and situation text of [extract_episode.py](../../8.test_episode_replay/extract_episode.py), the
questions of [test_episode_replay.py](../../8.test_episode_replay/test_episode_replay.py). Inputs: see the
[test 9 overview](../README.md).

## How to run

From the experiment folder, in the shared venv of test 9:

```bash
# Command Breakdown:
# cd tests/9.test_closed_loop     -> move into the test 9 folder, where the shared venv lives
# MUJOCO_GL=egl                   -> set for each command only: off-screen MuJoCo rendering through EGL (no display)
# .venv/bin/python                -> the Python interpreter of the shared venv
# 1.classic_episode_setup/check_simulator.py
#                                 -> reset, replay, calibration and rendering checks, no model
#   --episode N                   -> optional: episode id (default 42)
#   --records FILE                -> optional: test 8 records of the episode, for the cycle bounds (default: episode 42)
#   --last-step N                 -> optional: last step of the cycle instead of the one in the records
#   --dataset PATH                -> optional: the h5 file (default: cube_single_expert.h5 in the dataset folder)
# 1.classic_episode_setup/closed_loop.py
#                                 -> one closed-loop run, with the same MUJOCO_GL and interpreter
#   --policy rules|openjev        -> rules: the test 8 labels drive the loop (no model); openjev: the router (default)
#   --episode N                   -> optional: episode id (default 42); its test 8 records give the cycle bounds
#   --max-steps N                 -> optional: step cap (default 3 x the expert cycle)
#   --stall-steps N               -> optional: stop after N unchanged situation texts (default 12)
#   --finished-patience N         -> optional: stop after N 'finished' answers against the rules (default 3)
#   --cm-per-unit F               -> optional: the calibration constant (default 2.1)
#   --no-images                   -> optional: skip the frames
#   --microbatch N, --execution-mode, --model, --device
#                                 -> optional: OpenJev engine settings, as in test 8
cd tests/9.test_closed_loop
MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/check_simulator.py
MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/closed_loop.py --policy rules
MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/closed_loop.py --policy openjev
```

## Outputs (git-ignored)

- `check_simulator_<timestamp>.log`, `check_simulator_<timestamp>_calibration.json` and the frames in
  `check_simulator_<timestamp>/`, in this folder.
- `runs/<timestamp>_episode-<id>_<policy>/`: the log; `images/step_<t>.png` (the visited state, dataset camera) and
  `images/expert_step_<t>.png` (the stored expert frame at the same step index); the JSON, a superset of the
  perception JSON of the dataset: the run settings (`source`, `policy`, `goal`, `actions`, `mapping`, `stop_rules`),
  the expert reference (`expert`), `summary` (outcome, steps, final cube-to-target distance, path lengths and
  deviations from the expert's paths, steps per phase, agreement with the rules) and `states[t]` (perception dict,
  `router` view and answers with probabilities, OGBench `action`, `realized` move, `timing`).

Results: [RESULTS.md](../../../RESULTS.md).
