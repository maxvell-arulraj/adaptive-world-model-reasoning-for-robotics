# Round 6: mechanism detectors, a scene-level split and grasp-only training

Round 5 ([6.training-round-5](../6.training-round-5/README.md)) widened the dataset phase by phase. Round 6 reads the
same trajectories and narrows the question to two mechanisms seen in the robot's behaviour: **repeated unsuccessful
grasping** (`grasp_retry`: the gripper closes, the grasp does not hold, it closes again) and **lift-lower placement
loops** (`placement_loop`: with the cube above the target, the gripper lowers and lifts again and again). Detectors tag
every decision window, a scene-level split `split_v6` replaces the round 5 split, and the round 3 MLP and the round 4
GRU (history of 8 steps) are retrained from scratch on the grasp-retry rows only.

## Design

* **Detectors** ([mechanisms_v6.py](mechanisms_v6.py), version v6.0) read only stored states (gripper height, fingers,
  hold flag, cube and target offsets), never the task stage or the setup name. A grasp attempt starts where the fingers
  start closing and succeeds when the cube is held at stage 4 or beyond; two or more attempts on one cube, all failed
  but the last, form a `grasp_retry` chain. In a placement episode (from the first held step within 2 cm of the target
  sideways, while the cube stays held), two or more lift events (a rise of at least 0.5 cm after a descent of at least
  0.5 cm) make a `placement_loop`.
* **Roles** ([labels v5.0](../6.training-round-5/LABELS_v5.md) unchanged): a positive window inside a chain or loop is
  `problematic`; a negative one is `acceptable` if the chain's grasp succeeds within 36 steps or the placement makes
  genuine progress (stage advance, a new low at least 1 cm below every earlier height, or progress without a lift
  event), else `ambiguous` and left out. Only problematic and acceptable windows are training rows.
* **Split** ([splits/split_v6.json](splits/split_v6.json), from `assign_splits.py`): whole scenes (episodes) 0 to 97
  go 59 / 19 / 20 to train / validation / test; 98 to 100 and the final pool 101 to 130 stay out. A two-cube run is
  kept only when both its episodes share a split (49 runs left out). Simulated annealing with fixed seeds aims at
  60 / 20 / 20 shares of problematic runs, source families and acceptable runs; episodes 8 and 30 (the traced runs the
  progress rule was set on) and the heaviest source families are pinned to train. Rounds 7 and 8 reuse the split;
  round 9 derives `split_v9` from it.
* **Training** covers grasp retries only (placement loops sit on too few scenes for validation and test): MLP and
  GRU-8, seeds 0 to 2, through the unchanged [train_r3.py](../4.training-round-3/train_r3.py); best epoch by validation
  AP; threshold on validation (the largest with recall of at least 0.9, else F2-optimal). The test split is not scored.

## Scripts

| Script | Role |
|---|---|
| `mechanisms_v6.py`, `sources_v6.py` | detectors and window roles; the trajectories read and the split map |
| `audit_mechanisms.py`, `assign_splits.py` | coverage audit per mechanism and split; the scene-level split `split_v6` |
| `build_dataset_v6.py` | v5.0 windows under `split_v6` with mechanism tags and roles; rows of the chosen mechanisms |
| `run_training_grasp.sh`, `evaluate_v6.py` | six training runs; per-mechanism AP, AUROC, recall, false alarms, delay |
| `checks/run_checks.py` | 19 focused unit checks (detectors, traced runs, split rules, dataset) |

## How to run

From the experiment folder, with the experiment venv (no simulator), once the untracked round 3 rollouts and round 5
variants are regenerated ([round 3](../4.training-round-3/README.md), [round 5](../6.training-round-5/README.md)).

```bash
# Command Breakdown:
# .venv/bin/python 7.training-round-6/<script>      -> run a round 6 script with the experiment venv
# audit_mechanisms.py --name development            -> tag every window; report audit/audit_development.md and .json
#   --held-out-counts                               -> add counts (never listings) of the test and final rollouts
#   --name split_v6 --split-map split_v6            -> the same audit under splits/split_v6.json (audit_split_v6.*)
# build_dataset_v6.py --name v6_grasp               -> write dataset_v6_grasp.npz and dataset_v6_grasp_summary.json
#   --mechanisms grasp_retry --splits train val     -> rows = grasp-retry windows of the development splits only
# bash 7.training-round-6/run_training_grasp.sh     -> six runs into train_runs/ (MLP and GRU-8, seeds 0 to 2)
#   > <log> 2>&1                                    -> send output (>) and errors (2>&1) to run_training_grasp.out
# evaluate_v6.py --dataset <npz> --split val        -> score the validation rows of the dataset
#   --runs 7.training-round-6/train_runs/*_r6grasp_* -> the six run folders (the shell expands the * pattern)
#   --device cuda                                   -> score on the GPU, where the epoch and threshold were chosen
#   --out 7.training-round-6/evaluation/val_grasp   -> write evaluation/val_grasp.md and .json
# checks/run_checks.py                              -> the focused checks (unittest; reads only)
.venv/bin/python 7.training-round-6/audit_mechanisms.py --name development --held-out-counts
.venv/bin/python 7.training-round-6/audit_mechanisms.py --name split_v6 --split-map split_v6 --held-out-counts
.venv/bin/python 7.training-round-6/build_dataset_v6.py --name v6_grasp --mechanisms grasp_retry --splits train val
bash 7.training-round-6/run_training_grasp.sh > 7.training-round-6/run_training_grasp.out 2>&1
.venv/bin/python 7.training-round-6/evaluate_v6.py --dataset 7.training-round-6/dataset_v6_grasp.npz --split val --runs 7.training-round-6/train_runs/*_r6grasp_* --device cuda --out 7.training-round-6/evaluation/val_grasp
.venv/bin/python 7.training-round-6/checks/run_checks.py
```

## Outputs

Everything is written inside this folder and is not tracked (git-ignored): `audit/`, `dataset_v6_grasp.npz` with its
summary and build log, `train_runs/`, the `*.out` logs and `evaluation/`. `assign_splits.py` would rebuild the tracked
`splits/split_v6.json` (and `splits/split_v6.md`) that later rounds build on; regenerated rollouts can change it, so
it is not in the sequence above. 5 of the 19 checks read rollouts and fail until the round 3 and round 5 rollouts are
regenerated; the dataset check is skipped until `dataset_v6_grasp.npz` and round 5's `dataset_v5b2.npz` exist.

Results of this round: [../RESULTS.md](../RESULTS.md).
