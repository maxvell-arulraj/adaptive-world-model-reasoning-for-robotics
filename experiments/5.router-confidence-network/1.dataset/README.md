# Dataset of round 1: router answers on expert replays

[Experiment README](../README.md) · Round 1: [2.training-round-1](../2.training-round-1/README.md) · Round 2:
[3.training-round-2](../3.training-round-2/README.md)

This folder builds `dataset_v1`, the first table of the experiment: the training data of round 1, which round 2
extends with perturbed replays. Each row is one in-scope step of an expert episode of OGBench `cube_single_expert`:
the router is asked offline on the expert's state (a replay), its answer is scored against the stage 8 rules, and the
row holds the 77 features of `confidence_net.build_features` (schema `v1`), the labels and the metadata.

| Script | What it does |
|---|---|
| [measure_yaw_gain.py](measure_yaw_gain.py) | Fits the yaw gain of the arm (turn per unit of yaw command per step) on the expert records, standard library only. The network uses the value fixed as `YAW_GAIN_DEG` in [../confidence_net.py](../confidence_net.py). |
| [run_router.sh](run_router.sh) | Asks the router (flat nine-option next-action question, then the movement questions) through the stage 8 replay script of the OpenJev experiment in three chunks (a: episodes 42 and 51 to 70; b: 0 to 41; c: 43 to 50 and 71 to 97) and moves each chunk's per-step JSON and log into `router/`. |
| [build_dataset.py](build_dataset.py) | Joins the router answers, the stage 8 records and the perception JSON on (episode, step) and writes the table. |

**Labels.** `flag` is the strict label ("option A" in the code): wrong next action, axes or sign, or a step past the
remaining distance. `short` (a step smaller than expected) and `any_wrong` (flag or short) are for reporting only.
`yaw_target = clip(yaw_rel_sym / gain, -1, 1)` is the geometric yaw command; `yaw_mask` marks the open-finger steps
the yaw loss uses. **Splits** by episode: train 0 to 41 and 71 to 89, validation 42 to 50 and 90 to 97, test 51 to 70;
episodes 98 to 100 stay out (closed loop of test 10). The stage 8 records of episodes 42 to 70 are tracked in the
[stage 8 test](../../2.system-1-model-router-openjev/tests/8.test_episode_replay/README.md); the commands below
rebuild the other records and the perception JSON.

## How to run

From the experiment folder. The router runs in the OpenJev experiment venv (`../2.system-1-model-router-openjev/.venv`).

```bash
# Command Breakdown:
# MUJOCO_GL=egl                          -> off-screen MuJoCo rendering for this one command
# ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python -> the simulator venv of the OpenJev tests
# 4.training-round-3/prepare_episodes.py -> converts each episode to perception JSON, then extracts its stage 8 records
#   --episodes 0-41,71-100               -> the episodes without records in the stage 8 test; measure_yaw_gain.py reads
#                                           every file in records/, so a wider range (such as 0-130) adds episodes to its fit
#   --out-dir 1.dataset                  -> writes 1.dataset/records/ and 1.dataset/perception/
# for ep in {0..97}; do ... done         -> converts episodes 0 to 97 (the three splits) with the same venv into the default
#                                           outputs/ folder of the perception converter, the folder build_dataset.py reads
#   ../4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py -> the perception converter
#   --dataset ../../datasets/stablewm-data/datasets/ogbench/cube_single_expert.h5 -> the same dataset file prepare_episodes.py reads
#   --episode-id $ep --start-step 0 --end-step 201 --no-images -> one episode, steps 0 to 200, JSON only (no frames)
# python3 1.dataset/measure_yaw_gain.py  -> prints the fitted gain, a sign check and the target's agreement with the expert
# bash 1.dataset/run_router.sh           -> asks the router on the three chunks (about 2 hours on the GPU), into 1.dataset/router/
# .venv/bin/python 1.dataset/build_dataset.py -> builds the table with the experiment venv
#   --name v1                            -> output names dataset_v1.{npz,csv} and dataset_v1_summary.json
#   --split full                         -> the split above (smoke: a pipeline check on chunk a alone)
#   --replay 1.dataset/router/replay_*.json -> the router answers; a later file overrides an earlier one on the same step
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 4.training-round-3/prepare_episodes.py --episodes 0-41,71-100 --out-dir 1.dataset
for ep in {0..97}; do ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python ../4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py --dataset ../../datasets/stablewm-data/datasets/ogbench/cube_single_expert.h5 --episode-id $ep --start-step 0 --end-step 201 --no-images; done
python3 1.dataset/measure_yaw_gain.py
bash 1.dataset/run_router.sh
.venv/bin/python 1.dataset/build_dataset.py --name v1 --split full --replay 1.dataset/router/replay_*.json
```

## Outputs

All git-ignored, like the converter's own `outputs/` folder; the commands above recreate them: `records/` and
`perception/` (expert records and perception JSON), `router/` (per-step router answers and logs),
`dataset_<name>.{npz,csv}`, `dataset_<name>_summary.json` (counts and positives) and
`build_dataset_<name>_<stamp>.log`. The `.npz` holds `X` (rows × 77, float32, unscaled: the scaler is
fitted at training time), `Y` (rows × 9, named by `label_columns`), `feature_names`, one array per metadata column
(`episode`, `step`, `split`, `phase`, `fingers`, `router_action`, `router_p`, ...) and `yaw_gain_deg`.

Results (row and label counts, yaw gain): [../RESULTS.md](../RESULTS.md).
