#!/usr/bin/env bash
# Round 6, grasp retries only: the feed-forward network and the GRU with a history of 8 steps, from scratch, three seeds
# each, on the identical rows of dataset_v6_grasp (train and validation; the test split is not in the file). Run from
# the experiment folder:
#     bash 7.training-round-6/run_training_grasp.sh > 7.training-round-6/run_training_grasp.out 2>&1
#
# Command Breakdown:
# set -euo pipefail              -> stop at the first failing command, at an unset variable, or at a failure inside a pipe
# train_r3.py                    -> the unchanged round 3 / round 4 training script; run folders go to 7.training-round-6/train_runs/
#   --dataset <npz>              -> dataset_v6_grasp.npz: usable rows = problematic and acceptable grasp-retry windows
#   --name r6grasp_mlp | _gru8   -> run name (the evaluation groups the seeds by it)
#   (default model)              -> the round 3 MLP on the 71 current features
#   --model gru --history-len 8  -> the round 4 GRU over the last 8 stored steps (setup steps included)
#   --seed 0 1 2                 -> three seeds per network; model selection (best epoch) and the threshold use validation only
# evaluate_v6.py                 -> per-mechanism evaluation of the six runs on the validation rows (CPU)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=7.training-round-6
for s in 0 1 2; do
  $PY 4.training-round-3/train_r3.py --dataset $R/dataset_v6_grasp.npz --out-dir $R/train_runs --name r6grasp_mlp --seed $s > $R/train_r6grasp_mlp_seed$s.out 2>&1
  $PY 4.training-round-3/train_r3.py --dataset $R/dataset_v6_grasp.npz --out-dir $R/train_runs --name r6grasp_gru8 --model gru --history-len 8 --seed $s > $R/train_r6grasp_gru8_seed$s.out 2>&1
  echo "$(date +%T) seed $s done"
done
