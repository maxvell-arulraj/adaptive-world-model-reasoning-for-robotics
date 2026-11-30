# Round 4: a GRU memory in front of the decision network

[Experiment README](../README.md) · Round 3: [4.training-round-3](../4.training-round-3/README.md) · Labels: [LABELS_v3.md](../4.training-round-3/LABELS_v3.md)

Round 3 judges the router's proposal from the current state alone, but repeated ineffective attempts, a stall or an
oscillation only show over time. Round 4 adds a memory: a small causal GRU summarizes the last 16 observations and
executed actions of the rollout, and the decision network reads that summary next to the current state and proposal.
Dataset, labels, split manifest and evaluation rows stay those of round 3 (`dataset_v3`): only the memory changes.

| Script | What it does |
|---|---|
| [train_gru.py](train_gru.py) | Runs the round 3 training script [train_r3.py](../4.training-round-3/train_r3.py) with the model fixed to `gru`, into `5.training-round-4/train_runs/`; round 3's [evaluate.py](../4.training-round-3/evaluate.py) scores rounds 3 and 4 on identical rows |

## Architecture and recipe

```
history window (16 items of one rollout: observation block of step j, 31 values; action executed from j, 5 values)
    -> GRU, one layer, hidden 32 (zero memory when the history is empty; padding masked by the true length)
    -> memory summary (32)
memory summary + current features (71: state block, task context, router proposal and probabilities)
    -> Linear 103 to 128, ReLU, Dropout 0.1, Linear 128 to 64, ReLU, Dropout 0.1 -> Linear 64 to 1: intervention logit
current features -> Linear 71 to 128, ReLU, Dropout 0.1, Linear 128 to 64, ReLU, Dropout 0.1 -> Linear 64 to 1, tanh: yaw
```

* Code: [../history_net.py](../history_net.py) (`HistoryGRUNet`, `HistoryBuffer`, `HistoryScaler`, `HistoryPredictor`,
  `load_predictor`). GRU and decision network train jointly from scratch; the yaw pathway reads the current features only.
* The current proposal never enters the history, and the observation that results from it never enters the inputs.
* Windows never cross a rollout boundary. Training builds them from the stored step sequences with explicit lengths
  and right padding; at run time `HistoryBuffer` rebuilds the same window from `update(observation, executed action)`
  after every executed step and `reset()` at a simulator reset. The recurrent state never outlives the window.
* Recipe of round 3: weighted binary cross entropy with the rollout cap weights, Huber yaw loss on open-finger rows,
  AdamW, cosine schedule, early stopping on the validation average precision, best and last checkpoints, threshold
  and calibration on validation. `--history-len` (default 16) and `--gru-hidden` (default 32) set the memory; the
  other options of `train_r3.py` apply as well (`--target`, `--dropout`, `--lr`, ...).

## How to run

From the experiment folder, in the experiment venv, after building `4.training-round-3/dataset_v3.npz` and the round
3 runs as described in [round 3](../4.training-round-3/README.md).

```bash
# Command Breakdown:
# for s in 0 1 2; do ... done                    -> repeats the training for seeds 0, 1 and 2
# .venv/bin/python 5.training-round-4/train_gru.py -> one round 4 run with the experiment venv
#   --dataset 4.training-round-3/dataset_v3.npz  -> the round 3 table
#   --name r4 --seed $s                          -> run folder 5.training-round-4/train_runs/<stamp>_r4_seed<s>/
# .venv/bin/python 4.training-round-3/evaluate.py -> every method on the same eligible rows of one split
#   --dataset 4.training-round-3/dataset_v3.npz --split test -> the table and the split (also: val, final)
#   --runs 4.training-round-3/train_runs/*_r3_seed* 5.training-round-4/train_runs/*_r4_seed*
#                                                -> every seed of the round 3 and the round 4 runs to compare
#   --out 4.training-round-3/evaluation/test     -> output prefix: writes test.json and test.md there
for s in 0 1 2; do .venv/bin/python 5.training-round-4/train_gru.py --dataset 4.training-round-3/dataset_v3.npz --name r4 --seed $s; done
.venv/bin/python 4.training-round-3/evaluate.py --dataset 4.training-round-3/dataset_v3.npz --split test --runs 4.training-round-3/train_runs/*_r3_seed* 5.training-round-4/train_runs/*_r4_seed* --out 4.training-round-3/evaluation/test
```

## Outputs

`train_runs/<stamp>_<name>_seed<s>/` holds `config.json`, `scaler.json`, `history_scaler.json`, `checkpoint_best.pt`,
`checkpoint_last.pt`, `telemetry.csv`, `telemetry.json`, `curves.png`, `calibration_val.json` and `train.log`; the
comparison goes to `4.training-round-3/evaluation/<split>.{json,md}`. Both are git-ignored; the commands above
recreate them.

Results of round 4 against round 3: [../RESULTS.md](../RESULTS.md). The closed-loop test of both rounds (shadow and
applied mode) is [test 14](../../2.system-1-model-router-openjev/tests/14.test_intervention_network/README.md).
