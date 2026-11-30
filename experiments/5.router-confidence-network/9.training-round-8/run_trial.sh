#!/usr/bin/env bash
# Round 8 trial (about one hour): the repeated-disturbance setups with the router, on training scenes only, then the
# trial report against the round 7 baseline. Run from the experiment folder:
#     nohup bash 9.training-round-8/run_trial.sh > 9.training-round-8/run_trial.out 2>&1
#
# Command Breakdown:
# set -uo pipefail             -> stop at an unset variable; a failure inside a pipe counts as a failure
# PY / T9                      -> the experiment venv (reports) and the router-test venv (simulator and router)
# MUJOCO_GL=egl                -> off-screen rendering
# HF_HOME, HUGGINGFACE_HUB_CACHE -> the Hugging Face cache on the data drive, where the router model is stored
# step <name> <command...>     -> run one step, log its start, end and status to logs/<name>.out
# 1. generate_v8.py trial        -> 30 single-cube variants (edge_twist_repeat, nudge_repeat, mixed_repeat), router on
# 2. generate_v8.py trial_stack  -> 20 two-cube variants of the future held-out set; a setup check whose runs never
#                                   enter a dataset
# 3. check_repeats.py            -> how many planned repeats fired with the router
# 4. trial_report_v8.py          -> the fixed pass rules against the round 7 baseline (trial/report_<manifest>.md)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
R=9.training-round-8
L=$R/logs
mkdir -p $L
START=$(date +%s)
echo "round 8 trial start $(date -Iseconds)"

step() {
  local name=$1; shift
  echo "[$(date +%T)] $name: start"
  "$@" > $L/$name.out 2>&1
  local rc=$?
  echo "[$(date +%T)] $name: exit $rc"
  return $rc
}

step trial_generate $T9 $R/generate_v8.py --manifest trial || exit 1
step trial_stack_generate $T9 $R/generate_v8.py --manifest trial_stack || exit 1
step repeats $PY $R/check_repeats.py --manifest trial
step repeats_stack $PY $R/check_repeats.py --manifest trial_stack
cat $L/repeats.out $L/repeats_stack.out
step report $PY $R/trial_report_v8.py --manifest trial
step report_stack $PY $R/trial_report_v8.py --manifest trial_stack
cat $L/report.out
echo "round 8 trial end $(date -Iseconds), $(( ($(date +%s) - START) / 60 )) min"
