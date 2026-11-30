#!/usr/bin/env bash
# Round 7 in one go (about 8 hours): trial of the 11 grasp setups, fixed selection rule, main run on the train,
# validation and test scenes of split_v6 with a time limit, audit, dataset, training of both networks, evaluation on
# validation. Run from the experiment folder:
#     nohup bash 8.training-round-7/run_round7.sh > 8.training-round-7/run_round7.out 2>&1
#
# Command Breakdown:
# set -uo pipefail             -> stop at an unset variable; a failure inside a pipe counts as a failure (no -e: each
#                                 step below checks its own status, see "step")
# PY / T9                      -> the experiment venv (manifests, audit, dataset, training) and the router-test venv
#                                 (simulator and router)
# MUJOCO_GL=egl                -> off-screen rendering
# HF_HOME, HUGGINGFACE_HUB_CACHE -> the Hugging Face cache on the data drive, where the router model is stored
# STOP_MAIN                    -> no main-run variant starts after 7 h 20 min from the start, so that the dataset,
#                                 the training and the evaluation finish within about 8 hours
# step <name> <command...>     -> run one step, log its start, end and status; a failing generation step stops the
#                                 pipeline, a failing later step is logged and the next step still runs
# 1. make_manifest_v7.py trial (--rejected rejected_trial.json: the scenes on which the dry run did not reach the
#    hand-over are redrawn) and generate_v7.py trial on the GPU: 88 variants on training scenes
# 2. select_families.py: the fixed rule (keep a family with at least one problem run; weight 1 + 3 x yield) and the
#    allocation of 330 / 165 / 165 variants; make_manifest_v7.py main, dry run without the model, the same manifest
#    with the rejected scenes banned
# 3. generate_v7.py main --stop-at: the main run, interleaved over splits and families, resumable
# 4. audit_v7.py (coverage; test counted only), build_dataset_v7.py (grasp-retry rows, train and val), train_r3.py
#    (MLP and GRU-8, seeds 0 to 2), evaluate_v6.py on validation (round 7 networks, and the round 6 networks on the
#    same rows for the effect of the data)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
R=8.training-round-7
L=$R/logs
mkdir -p $L
START=$(date +%s)
STOP_MAIN=$((START + 7 * 3600 + 20 * 60))
echo "round 7 start $(date -Iseconds); main-run variants start until $(date -d @$STOP_MAIN -Iseconds)"

step() {
  local name=$1; shift
  echo "[$(date +%T)] $name: start"
  "$@" > $L/$name.out 2>&1
  local rc=$?
  echo "[$(date +%T)] $name: exit $rc"
  return $rc
}

step trial_manifest $PY $R/make_manifest_v7.py --name trial --splits train --per-family 8 --batch 1 --rejected rejected_trial.json || exit 1
step trial_generate $T9 $R/generate_v7.py --manifest trial || exit 1
step selection $PY $R/select_families.py --trial trial --name main --totals 330 165 165 || exit 1
cat $R/manifest/selection_main.md
step main_manifest $PY $R/make_manifest_v7.py --name main --splits train val test --allocation $R/manifest/selection_main.json --batch 2 --exclude-r7 trial || exit 1
step main_dry_run $T9 $R/generate_v7.py --manifest main --dry-run || exit 1
step main_manifest_banned $PY $R/make_manifest_v7.py --name main --splits train val test --allocation $R/manifest/selection_main.json --batch 2 \
     --exclude-r7 trial --rejected rejected_main.json || exit 1
cat $L/main_manifest_banned.out
step main_generate $T9 $R/generate_v7.py --manifest main --stop-at $STOP_MAIN || exit 1
tail -2 $L/main_generate.out

step audit $PY $R/audit_v7.py --name after_main
step dataset $PY $R/build_dataset_v7.py --name v7_grasp --mechanisms grasp_retry --splits train val
tail -4 $L/dataset.out
for s in 0 1 2; do
  step train_mlp_seed$s $PY 4.training-round-3/train_r3.py --dataset $R/dataset_v7_grasp.npz --out-dir $R/train_runs --name r7grasp_mlp --seed $s
  step train_gru8_seed$s $PY 4.training-round-3/train_r3.py --dataset $R/dataset_v7_grasp.npz --out-dir $R/train_runs --name r7grasp_gru8 --model gru \
       --history-len 8 --seed $s
done
step evaluate $PY 7.training-round-6/evaluate_v6.py --dataset $R/dataset_v7_grasp.npz --split val --runs $R/train_runs/*_r7grasp_* --device cuda \
     --out $R/evaluation/val_grasp
step evaluate_r6_networks $PY 7.training-round-6/evaluate_v6.py --dataset $R/dataset_v7_grasp.npz --split val --runs 7.training-round-6/train_runs/*_r6grasp_* \
     --device cuda --out $R/evaluation/val_grasp_r6_networks
echo "round 7 end $(date -Iseconds), $(( ($(date +%s) - START) / 60 )) min"
