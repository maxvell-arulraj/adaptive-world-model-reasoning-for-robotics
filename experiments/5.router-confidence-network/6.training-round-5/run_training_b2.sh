#!/usr/bin/env bash
# Retraining after batch 2 of round 5: three training sets on identical validation windows. Run from the experiment folder:
#     bash 6.training-round-5/run_training_b2.sh > 6.training-round-5/run_training_b2.out 2>&1
#
# Command Breakdown:
# set -euo pipefail          -> stop at the first failing command, at an unset variable, or at a failure inside a pipe
# datasets                   -> v5b2_source (training rows: round 3 rollouts only), v5b2_upto1 (round 3 rollouts and the variants up
#                               to batch 1), v5b2 (everything up to batch 2); the validation split is the same in all three
# train_r3.py                -> the unchanged round 3 / round 4 training script; run folders go to 6.training-round-5/train_runs/
#   --name r5b2<model>_<set> -> run name (the evaluation groups the seeds by it)
#   (default model)          -> the round 3 MLP on the 71 current features
#   --model gru --history-len 8 | 16 -> the round 4 GRU with a history of 8 or 16 stored steps
#   --seed 0 1 2             -> three seeds per configuration
# evaluate_v5.py             -> per-category evaluation of all 27 runs on the validation windows of v5b2 (CPU)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=6.training-round-5
for d in v5b2_source v5b2_upto1 v5b2; do
  for s in 0 1 2; do
    $PY 4.training-round-3/train_r3.py --dataset $R/dataset_$d.npz --out-dir $R/train_runs --name r5b2mlp_$d --seed $s > $R/train_r5b2mlp_${d}_seed$s.out 2>&1
    $PY 4.training-round-3/train_r3.py --dataset $R/dataset_$d.npz --out-dir $R/train_runs --name r5b2gru8_$d --model gru --history-len 8 --seed $s > $R/train_r5b2gru8_${d}_seed$s.out 2>&1
    $PY 4.training-round-3/train_r3.py --dataset $R/dataset_$d.npz --out-dir $R/train_runs --name r5b2gru16_$d --model gru --history-len 16 --seed $s > $R/train_r5b2gru16_${d}_seed$s.out 2>&1
    echo "$(date +%T) $d seed $s done"
  done
done
$PY $R/evaluate_v5.py --dataset $R/dataset_v5b2.npz --split val --runs $R/train_runs/*_r5b2* --device cpu --out $R/evaluation/val_after_batch2
