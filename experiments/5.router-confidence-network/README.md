# Experiment 5: a confidence network for the OpenJev router

A small network that sits next to the System 1 router of the
[OpenJev experiment](../2.system-1-model-router-openjev/README.md) and scores, at every step of the closed loop in the
OGBench cube task, how likely the router's current decision is to lead into a failure. The adaptive reasoning system
([model-adaptive-world-model](../../model-adaptive-world-model/README.md)) uses the round 9 network as its confidence
gate: a score at or above the calibrated threshold, inside the gate's scope (the grasp phase), hands the step to the
world-model branch.

The network reads the numbers behind the router's situation text (perception of the gripper and cubes, rule words,
the cube's yaw offset) and the router's own answers with their probabilities. From round 4 on, a GRU also reads a
rolling window of the last observations and executed actions; the round 9 gate adds four hand-made history summaries.
Rounds 1 and 2 also train a yaw head that turns the gripper toward the cube.

## Rounds

| Folder | Round | What changed |
|---|---|---|
| [1.dataset](1.dataset/README.md), [2.training-round-1](2.training-round-1/README.md) | 1 | expert replays of the dataset episodes, router answers, a strict rule-disagreement label and a geometric yaw target; MLP (feature schema v1, 77 features) |
| [3.training-round-2](3.training-round-2/README.md) | 2 | adds perturbed replays (failed grasps, opening traps, dropped cubes) generated in the simulator |
| [4.training-round-3](4.training-round-3/README.md) | 3 | the stage 13 router loop with injected disturbances, a seeded manifest-driven generator, an outcome-based intervention target ([LABELS_v3.md](4.training-round-3/LABELS_v3.md)), feature schema v3 (71 features) |
| [5.training-round-4](5.training-round-4/README.md) | 4 | a GRU memory over the last 16 steps in front of the decision network |
| [6.training-round-5](6.training-round-5/README.md) | 5 | a template-driven expanded dataset and labels on 12-step windows ([LABELS_v5.md](6.training-round-5/LABELS_v5.md)) |
| [7.training-round-6](7.training-round-6/README.md) | 6 | detectors of two failure mechanisms (repeated grasp retries, lift-lower placement loops), the scene-level split `split_v6`, grasp-only training |
| [8.training-round-7](8.training-round-7/README.md) | 7 | a larger and broader grasp-retry dataset; both networks retrained |
| [9.training-round-8](9.training-round-8/README.md) | 8 | a disturbance at every new grasp, per-run labels for error analysis, held-out sets |
| [10.training-round-9](10.training-round-9/README.md) | 9 | failure volume by type, the split `split_v9`, per-type weights, ablation study, **final gate** |

Each round reuses the modules of the earlier rounds (round 9 imports code from rounds 3, 5, 6, 7 and 8), so every
round folder keeps its code. Results of every round: [RESULTS.md](RESULTS.md).

## Shared modules

| File | Role |
|---|---|
| [confidence_net.py](confidence_net.py) | feature schemas (`v1`, `v3`), labels, current-state network, scaler, run-time predictor |
| [history_net.py](history_net.py) | history window and its scaler, the GRU network, the run-time history predictor |
| [requirements.txt](requirements.txt), [requirements-freeze.txt](requirements-freeze.txt) | dependencies of the experiment venv (torch, numpy, pandas, scikit-learn, matplotlib, tensorboard) and their exact versions |

## Setup

```bash
# Command Breakdown:
# ~/.local/bin/uv venv --python=3.12 .venv       -> create the experiment venv with Python 3.12 (git-ignored)
# ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
#                                               -> install torch (CUDA build), numpy, pandas, scikit-learn, matplotlib, tensorboard
#   -r requirements-freeze.txt                  -> (alternative) the exact versions used for the results
~/.local/bin/uv venv --python=3.12 .venv
~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
```

The rollout generators and the closed loops run in the simulator venv of the OpenJev tests
(`../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv`), which holds MuJoCo, OGBench and the router.
They also need the OGBench dataset `cube_single_expert.h5` under `$STABLEWM_HOME/datasets/ogbench/` (download steps in
the [root README](../../README.md)) and, for router runs, the OpenJev-4B model in the Hugging Face cache.

The router loop reads the expert records of each episode (`episode-<id>_steps.json`): episodes 42 to 70 from the
stage 8 folder of the OpenJev tests, the others from two folders here. Both folders are git-ignored and rebuilt from
the dataset in about one minute, in the original layout (`1.dataset/measure_yaw_gain.py` reads every file of
`1.dataset/records/`, so no other episode may go there):

```bash
# Command Breakdown:
# MUJOCO_GL=egl                                  -> off-screen MuJoCo rendering
# ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
#                                               -> the simulator venv of the OpenJev tests
# 4.training-round-3/prepare_episodes.py         -> converts each episode to perception JSON, then extracts its records
#   --episodes 0-41,71-100 --out-dir 1.dataset   -> the round 1 episodes into 1.dataset/records/ (perception JSON in 1.dataset/perception/)
#   --episodes 101-130                           -> the final pool of round 3 into 4.training-round-3/episodes/ (the default)
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 4.training-round-3/prepare_episodes.py --episodes 0-41,71-100 --out-dir 1.dataset
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 4.training-round-3/prepare_episodes.py --episodes 101-130
```

## Reproducing

1. **Use the shipped gate.** `10.training-round-9/train_runs/20261114-115854_F-gru-h16-dec64-lr3e4-sum_seed1/` is the
   gate loaded by the adaptive reasoning system; nothing has to run in this folder.
2. **Retrain, evaluate and calibrate from the tracked datasets.** The four `10.training-round-9/dataset_v9_grasp*.npz`
   files hold the training, validation and held-out rows. Training, the ablation stages and the final evaluation are
   described in [10.training-round-9/README.md](10.training-round-9/README.md); the threshold calibration is
   `calibrate_gate.py` of the adaptive reasoning system.
3. **Regenerate everything.** Rebuild the expert records (above), then the rollouts of rounds 3 to 9 from the tracked
   manifests (`manifest/*.json` of each round), the labels, the splits and the datasets, round by round as each round
   README describes. This takes tens of GPU hours with one router process at a time on an 8 GB GPU (for example
   about 11.5 hours for round 3, 7.4 hours for the round 7 main run and 6.6 hours for the six round 9 batches).

## Checks

* `4.training-round-3/checks/run_checks.py`: 11 unit checks run on the tracked files; 6 more need `--dataset` and
  `--runs` (a regenerated round 3 dataset and its rollouts).
* `8.training-round-7/checks/run_checks.py` and `9.training-round-8/checks/run_checks.py` run on the tracked manifests.
* `6.training-round-5/checks/run_checks.py` and `7.training-round-6/checks/run_checks.py` read the round 3 and round 5
  rollouts and datasets, so they need those regenerated first.
* The gate consistency test of the adaptive reasoning system (`model-adaptive-world-model/tests/test_gate.py`) replays the
  round 9 rollouts through the on-line gate path; it needs the round 9 rollouts regenerated.
