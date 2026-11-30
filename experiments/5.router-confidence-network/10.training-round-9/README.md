# Round 9: failure volume by type, balanced sets and the final gate

Round 8 showed that no new disturbance setup makes the router fail much more often. Round 9 therefore relies on
volume: the four setups that already produce failures (`twist_nudge_at_close`, `twist_edge_strong`, `pad_edge_grasp`,
`edge_twist_grasp`) are run, mostly at the severe level, on the train, validation and test scenes (570 router runs in
six batches). The scene split is then redrawn so that the problem windows fall 60 / 20 / 20 (`split_v9`), the positive
training rows are weighted per failure type, and an ablation study (stages A to F) selects the network.

The selected network, `F-gru-h16-dec64-lr3e4-sum` (a GRU over the last 16 steps, decision part 64-32, learning rate
3e-4, plus the four hand-made history summaries; 22,722 parameters), seed 1, is the confidence gate of the adaptive reasoning
system ([model-adaptive-world-model](../../../model-adaptive-world-model/README.md)).

## Sets and failure types

* **train / validation / test (held-out set 2)**: the scene-level split `split_v9` ([splits/split_v9.json](splits/split_v9.json)),
  built by `resplit_v9.py` from `split_v6` by moving whole scenes into train.
* **stuck (held-out set 3)**: two-cube runs with a never-fixed chain of 3 or more grasp tries, from any split.
* **synthetic two-cube (held-out set 1)**: the `heldout_synth2` runs of round 8 (episodes 98 to 100, moved cubes and target).
* Failure types of a problem window (labels v5.0, round 6 detectors): `cube_pushed`, `grip_slipped`, `slow` (a whole
  window without progress), `other`.

## Tracked artifacts

| Path | Content |
|---|---|
| `dataset_v9_grasp.npz` | training set: grasp-retry windows of rounds 3 to 9; train 1,179 rows (316 problem windows), validation 366 rows (106) |
| `dataset_v9_grasp_test.npz`, `dataset_v9_grasp_synth.npz`, `dataset_v9_grasp_stuck.npz` | the three held-out sets (test, synthetic two-cube, stuck) |
| [train_runs/20261114-115854_F-gru-h16-dec64-lr3e4-sum_seed1/](train_runs/20261114-115854_F-gru-h16-dec64-lr3e4-sum_seed1/config.json) | the shipped gate: config, scalers, `summary.json` (checkpoint rules), validation rows, and the checkpoints of the rules `smooth10` (epoch 30), `best_ap`, `best_loss`, `last` |
| [eval/eval_runs.csv](eval/eval_runs.csv) | final scores of the five finalist types (5 seeds each) on validation, test, synthetic and stuck sets; reference of `calibrate_gate.py` |
| `ablation/stage_*.json` | the ablation stages A to F (configurations and seeds) |
| `manifest/` | the six batches (`night1` to `night6`): manifests, allocations, setups rejected by the dry runs |

## Scripts

| Script | Role |
|---|---|
| `make_manifest_v9.py`, `prepare_manifest.py`, `collect_rejected.py` | write a batch manifest, dry-run it until every variant reaches the hand-over, collect rejected setups |
| `generate_v9.py`, `run_night_batch.sh` | router runs of a manifest (simulator + OpenJev-4B), then the per-run labels |
| `sources_v9.py`, `run_labels.py` | the runs of rounds 3 to 9 and their per-run labels |
| `balance_report.py`, `resplit_v9.py` | contents of every set by failure type; the scene split `split_v9` |
| `build_dataset_v9.py` | the grasp-retry datasets (`--set dev`, `test`, `stuck`, `synth`) |
| `models_v9.py`, `train_v9.py` | networks (`mlp`, `mlp_hist`, GRU/LSTM) and the trainer (type weights, four checkpoint rules) |
| `run_ablation.py`, `results_v9.py`, `figures_v9.py` | one ablation stage, its result tables and its figures |
| `eval_v9.py` | final scores of chosen configurations on validation and the held-out sets |

## How to run

All commands run from the experiment folder. Retraining and evaluation need only the tracked datasets:

```bash
# Command Breakdown:
# .venv/bin/python 10.training-round-9/train_v9.py   -> train one network on the tracked round 9 dataset
#   --dataset 10.training-round-9/dataset_v9_grasp.npz -> train and validation rows
#   --name F-gru-h16-dec64-lr3e4-sum                   -> run name (folder train_runs/<stamp>_<name>_seed<seed>)
#   --model gru --history-len 16 --hidden 64 32        -> GRU over the last 16 steps, decision part 64-32
#   --lr 3e-4 --summaries --type-weights               -> learning rate, the four history summaries, per-type weights
#   --epochs 600 --seed 1                              -> the recipe of the shipped gate (about 2.5 minutes on the GPU)
# .venv/bin/python 10.training-round-9/run_ablation.py --stage F --workers 4
#                                                    -> every configuration and seed of ablation/stage_F.json, 4 at a time
# .venv/bin/python 10.training-round-9/results_v9.py -> ablation tables (ablation/results*.csv, results.md)
# .venv/bin/python 10.training-round-9/eval_v9.py --configs F-gru-h16-dec64-lr3e4-sum --out-name eval
#                                                    -> scores on validation, test, synthetic and stuck sets
#                                                       (eval/eval_runs.csv, eval/eval_summary.md)
.venv/bin/python 10.training-round-9/train_v9.py --dataset 10.training-round-9/dataset_v9_grasp.npz --name F-gru-h16-dec64-lr3e4-sum --model gru --history-len 16 --hidden 64 32 --lr 3e-4 --summaries --type-weights --epochs 600 --seed 1
.venv/bin/python 10.training-round-9/run_ablation.py --stage F --workers 4
.venv/bin/python 10.training-round-9/results_v9.py
.venv/bin/python 10.training-round-9/eval_v9.py --configs F-gru-h16-dec64-lr3e4-sum --out-name eval
```

Rebuilding the datasets needs the rollouts of rounds 3 to 9 (regenerated from the tracked manifests, see
[../README.md](../README.md)); the round 9 batches need the simulator venv of the OpenJev tests and the router model:

```bash
# Command Breakdown:
# MUJOCO_GL=egl                                      -> off-screen MuJoCo rendering
# <test 9 venv>/bin/python 10.training-round-9/generate_v9.py --manifest night1
#                                                    -> the router runs of one tracked batch manifest into runs/night1/
#   --dry-run                                        -> rule policy only, no router (checks that every setup reaches the hand-over)
# .venv/bin/python 10.training-round-9/run_labels.py --name development --splits train val
#                                                    -> per-run labels of the development splits (labels/)
#   --name test --splits test --open-held-out        -> the same for the test split
# .venv/bin/python 10.training-round-9/resplit_v9.py -> splits/split_v9.json (problem windows 60 / 20 / 20)
# .venv/bin/python 10.training-round-9/build_dataset_v9.py --name v9_grasp --mechanisms grasp_retry --splits train val
#                                                    -> dataset_v9_grasp.npz; --set test | stuck | synth with --splits test
#                                                       gives the held-out sets (names v9_grasp_test, _stuck, _synth)
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 10.training-round-9/generate_v9.py --manifest night1
.venv/bin/python 10.training-round-9/run_labels.py --name development --splits train val
.venv/bin/python 10.training-round-9/run_labels.py --name test --splits test --open-held-out
.venv/bin/python 10.training-round-9/resplit_v9.py
.venv/bin/python 10.training-round-9/build_dataset_v9.py --name v9_grasp --mechanisms grasp_retry --splits train val
.venv/bin/python 10.training-round-9/build_dataset_v9.py --set test --name v9_grasp_test --mechanisms grasp_retry --splits test
```

## Outputs

The scripts write `runs/`, `runs_dry/`, `labels/`, `logs/`, `train_runs/` (new runs), `eval/` reports and scores,
`ablation/` tables and figures, and `balance_report.md`. These outputs are git-ignored; the files listed under
"Tracked artifacts" are the only ones kept. Results of the round: [../RESULTS.md](../RESULTS.md).
