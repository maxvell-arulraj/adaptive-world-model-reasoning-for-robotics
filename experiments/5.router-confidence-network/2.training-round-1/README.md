# Round 1: the confidence network on expert replays

[Experiment README](../README.md) · Data: [1.dataset](../1.dataset/README.md) · Round 2:
[3.training-round-2](../3.training-round-2/README.md)

Round 1 is the first training round. It trains a small fully connected network on `dataset_v1` (expert replays, built
in [1.dataset](../1.dataset/README.md)) with two heads: a flag head that predicts whether the router's answer at this
step disagrees with the rules (the strict label `flag`), and a yaw head that predicts the geometric yaw command that
turns the gripper toward the cube. The model, the 77 features and the scaler are in
[../confidence_net.py](../confidence_net.py); round 2 reuses both scripts unchanged on a larger table.

| Script | What it does |
|---|---|
| [train.py](train.py) | Trains one run with per-epoch telemetry; never reads the test split. |
| [evaluate.py](evaluate.py) | Scores the best checkpoint of a run on one split: flag metrics at 0.5, AUROC, average precision, a threshold sweep, a breakdown per rule phase, the yaw head against the target and the expert, and two baselines. |

## Architecture and recipe

| Item | Definition |
|---|---|
| Input | 77 features standardized with the mean and standard deviation of the training split (binary columns untouched) |
| Trunk | Linear 77 to 128, ReLU, Dropout 0.1, Linear 128 to 64, ReLU, Dropout 0.1 |
| Heads | flag: Linear 64 to 1, one logit, sigmoid = p(router wrong), flagged at 0.5; yaw: Linear 64 to 1, tanh, command in [-1, 1] |
| Parameters | 18 370 |
| Loss | binary cross entropy on the flag, positive weight = negatives / positives of the training split (`--pos-weight` overrides), plus 1.0 × Huber loss on the yaw head over open-finger steps only |
| Optimization | AdamW, learning rate 1e-3, weight decay 1e-4; 5 warm-up epochs, then cosine decay to 0, stepped per batch; batches of 64; gradient clipping at global norm 1.0 |
| Stopping | up to 200 epochs; early stopping after 30 epochs without a better validation average precision (validation loss when the validation split holds fewer than two positives) |
| Seed, device | seed 0 for Python, NumPy and torch; CUDA when available, the CPU also works |

The best checkpoint by the selection metric is the one evaluated and the one the closed loop loads. The baselines of
`evaluate.py` are a logistic regression on the same standardized features (balanced class weights) and a rule on the
router's own probabilities (flag when 1 minus the probability of the chosen action, or of the smallest among the
chosen action and the step answers, reaches a threshold chosen on the validation split by F1).

## How to run

From the experiment folder, in the experiment venv, after building `1.dataset/dataset_v1.npz`.

```bash
# Command Breakdown:
# .venv/bin/python 2.training-round-1/train.py   -> trains one run with the experiment venv
#   --dataset 1.dataset/dataset_v1.npz           -> the round 1 table
#   --name v1                                    -> the run folder becomes 2.training-round-1/runs/<stamp>_v1/
#   --tensorboard                                -> (optional, not used below) also writes TensorBoard events
# .venv/bin/python 2.training-round-1/evaluate.py -> evaluates the best checkpoint of one run
#   --run 2.training-round-1/runs/*_v1           -> the run folder (the pattern must match exactly one folder)
#   --split test / --split val                   -> the split to score (default: test)
.venv/bin/python 2.training-round-1/train.py --dataset 1.dataset/dataset_v1.npz --name v1
.venv/bin/python 2.training-round-1/evaluate.py --run 2.training-round-1/runs/*_v1 --split test
.venv/bin/python 2.training-round-1/evaluate.py --run 2.training-round-1/runs/*_v1 --split val
```

## Outputs

`train.py` writes `runs/<stamp>_<name>/`: `config.json`, `scaler.json`, `checkpoint_best.pt`, `checkpoint_last.pt`,
`telemetry.csv` and `telemetry.json` (per epoch: losses, flag metrics on both splits, yaw error, learning rate,
gradient norm, GPU memory and utilization, epoch time), `curves.png`, `train.log` and, with `--tensorboard`,
`tensorboard/`. `evaluate.py` adds `evaluation_<split>.{json,md}` and `pr_curve_<split>.png` to the same folder.
`runs/` is git-ignored; the commands above recreate it.

Results of round 1: [../RESULTS.md](../RESULTS.md). The closed-loop test of this checkpoint is
[test 10](../../2.system-1-model-router-openjev/tests/10.test_confidence_network/README.md) of the OpenJev experiment.
