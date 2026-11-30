#!/usr/bin/env bash
# Round 8, trial 3 (about one hour): the grip-slip and too-high-close setups with the router on training scenes, then
# the run labels, the report against the fixed pass rules and the checks. Run from the experiment folder:
#     nohup bash 9.training-round-8/run_trial3.sh > 9.training-round-8/run_trial3.out 2>&1
#
# Command Breakdown:
# set -uo pipefail             -> stop at an unset variable; a failure inside a pipe counts as a failure
# PY / T9                      -> the experiment venv (labels, report) and the router-test venv (simulator and router)
# MUJOCO_GL=egl                -> off-screen rendering
# HF_HOME, HUGGINGFACE_HUB_CACHE -> the Hugging Face cache on the data drive, where the router model is stored
# step <name> <command...>     -> run one step, log its start, end and status to logs/<name>.out
# 1. generate_v8.py trial3      -> 60 variants on training scenes (slip_grasp 30, twist_nudge_at_close 10,
#                                  high_router_close_first 10, high_router_close_stack 10), router on
# 2. run_labels.py              -> the per-run labels of the training and validation runs, trial 3 included
# 3. trial3_report.py           -> the fixed pass rules (trial/report_trial3.md)
# 4. checks/run_checks.py       -> the round 8 checks
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
R=9.training-round-8
L=$R/logs
mkdir -p $L
START=$(date +%s)
echo "round 8 trial 3 start $(date -Iseconds)"

step() {
  local name=$1; shift
  echo "[$(date +%T)] $name: start"
  "$@" > $L/$name.out 2>&1
  local rc=$?
  echo "[$(date +%T)] $name: exit $rc"
  return $rc
}

step trial3_generate $T9 $R/generate_v8.py --manifest trial3 || exit 1
step trial3_labels $PY $R/run_labels.py --name development --splits train val
step trial3_report $PY $R/trial3_report.py
cat $L/trial3_report.out
step trial3_checks $PY $R/checks/run_checks.py
tail -n 3 $L/trial3_checks.out
echo "round 8 trial 3 end $(date -Iseconds), $(( ($(date +%s) - START) / 60 )) min"
