# Round 7: a larger and broader grasp-retry dataset, both networks retrained

Round 6 ([7.training-round-6](../7.training-round-6/README.md)) had only 11 problematic grasp-retry windows in
validation. Round 7 generates far more repeated grasping, with a broad range of bad grasps, on the train, validation and
test scenes of `split_v6` (a trial of 11 grasp setups, a selection rule fixed before the trial, then a main run under a
time limit), and retrains the round 3 MLP and the round 4 GRU (history of 8 steps) from scratch on the larger dataset
`v7_grasp`. Labels v5.0, the round 5 generator and the round 6 detectors, roles, builder and evaluation are unchanged.

## Design

* **Setups** ([families_v7.py](families_v7.py)): eight round 5 families unchanged and three new ones,
  `edge_twist_grasp` (cube at the pad edge with a twisted gripper), `high_grasp` (fingers close too high on the cube)
  and `nudge_at_close` (cube shifted along the pads as the fingers start closing). Each setup hands the scene to the
  router at or right after a grasp; the router may recover or fail again.
* **Manifests** (`make_manifest_v7.py`; tracked: `manifest/manifest_trial.json` with 88 variants, `manifest_main.json`
  with 657): each variant draws its strength (cycle mild, moderate, severe, moderate, severe), direction, side and
  timing from its own seed; a family is bound to one scene from the variant's split in `split_v6`; scenes where a dry
  run (rule policy, no router) misses the hand-over are redrawn (`rejected_*.json`). Splits and families are
  interleaved, so a run stopped by its time limit keeps every share. Test variants are counted, never listed.
* **Selection rule** (`select_families.py`, fixed before a trial of 8 variants per setup on training scenes): keep a
  family when at least one trial run holds a problematic grasp-retry window (with fewer than four, add the families with
  the most failed attempts in retry chains up to four); weight each kept family 1 + 3 x (problem runs / valid trial
  runs) and share the main run (330 / 165 / 165 variants for train / validation / test) by weight, at least 4 per
  family and split. Outcome ([manifest/selection_main.json](manifest/selection_main.json)): `edge_twist_grasp`,
  `nudge_at_close`, `corner_grasp_stack`, and `high_grasp` by the fallback.

## Scripts

| Script | Role |
|---|---|
| `families_v7.py`, `sources_v7.py` | the 11 grasp setups; the trajectories of rounds 3, 5 and 7 under `split_v6` |
| `make_manifest_v7.py`, `select_families.py` | deterministic manifests; selection rule and main-run allocation |
| `generate_v7.py` | runs a manifest in the simulator (resumable; `--stop-at` time limit; `--dry-run` without router) |
| `audit_v7.py`, `build_dataset_v7.py` | coverage per split, round and generator; the round 6 builder on round 7 data |
| `run_round7.sh` | end-to-end run (about 8 hours); it reruns the trial and selection and rewrites `manifest/` |
| `checks/run_checks.py` | 7 focused unit checks (setups, manifests, selection, reports, dataset) |

## How to run

From the experiment folder. Router runs need the simulator venv and router model ([../README.md](../README.md)); the
dataset needs the round 3 and round 5 trajectories, and the last evaluation the round 6 training runs.

```bash
# Command Breakdown:
# for m in trial main; do ... done                  -> run the generator for the trial manifest, then the main one
#   MUJOCO_GL=egl                                   -> off-screen MuJoCo rendering
#   ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python -> simulator venv (MuJoCo, OGBench)
#   8.training-round-7/generate_v7.py --manifest $m -> router runs of that tracked manifest into runs/<manifest>/
# .venv/bin/python                                  -> the experiment venv for every other step
# audit_v7.py --name after_main                     -> coverage report audit/audit_after_main.md and .json
# build_dataset_v7.py --name v7_grasp               -> write dataset_v7_grasp.npz from rounds 3, 5 and 7
#   --mechanisms grasp_retry --splits train val     -> grasp-retry rows of the development splits only
# for s in 0 1 2; do ... done                       -> repeat both training calls with seeds 0, 1, 2 (--seed $s)
#   4.training-round-3/train_r3.py                  -> the unchanged trainer; --dataset input, --out-dir run folder
#   --name r7grasp_mlp | r7grasp_gru8               -> the MLP (default), or the GRU with --model gru --history-len 8
# 7.training-round-6/evaluate_v6.py --split val     -> round 6 evaluation on the validation rows of --dataset
#   --runs <run folders>                            -> the round 7 runs, then the round 6 runs on the same rows
#   --device cuda --out <path>                      -> score on the GPU; write <path>.md and .json
# 8.training-round-7/checks/run_checks.py           -> the focused checks (unittest; reads only)
for m in trial main; do MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 8.training-round-7/generate_v7.py --manifest $m; done
.venv/bin/python 8.training-round-7/audit_v7.py --name after_main
.venv/bin/python 8.training-round-7/build_dataset_v7.py --name v7_grasp --mechanisms grasp_retry --splits train val
for s in 0 1 2; do
  .venv/bin/python 4.training-round-3/train_r3.py --dataset 8.training-round-7/dataset_v7_grasp.npz --out-dir 8.training-round-7/train_runs --name r7grasp_mlp --seed $s
  .venv/bin/python 4.training-round-3/train_r3.py --dataset 8.training-round-7/dataset_v7_grasp.npz --out-dir 8.training-round-7/train_runs --name r7grasp_gru8 --model gru --history-len 8 --seed $s
done
.venv/bin/python 7.training-round-6/evaluate_v6.py --dataset 8.training-round-7/dataset_v7_grasp.npz --split val --runs 8.training-round-7/train_runs/*_r7grasp_* --device cuda --out 8.training-round-7/evaluation/val_grasp
.venv/bin/python 7.training-round-6/evaluate_v6.py --dataset 8.training-round-7/dataset_v7_grasp.npz --split val --runs 7.training-round-6/train_runs/*_r6grasp_* --device cuda --out 8.training-round-7/evaluation/val_grasp_r6_networks
.venv/bin/python 8.training-round-7/checks/run_checks.py
```

## Outputs

Everything is written inside this folder and is not tracked (git-ignored): `runs/`, `runs_dry/`, `logs/`, `*.out`,
`audit/`, `dataset_v7_grasp.npz` with its summary and build log, `train_runs/`, `evaluation/`, `manifest/*.md`. The
original main run completed the first 604 of the 657 variants before its time limit (`--stop-at`). The checks run on
the tracked manifests; the dataset check waits for `dataset_v7_grasp.npz` and round 6's `dataset_v6_grasp.npz`.

Results of this round: [../RESULTS.md](../RESULTS.md).
