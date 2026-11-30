#!/usr/bin/env bash
# Round 8, step 2 (about three hours): trial 2 with the router on training scenes and its report against the round 7
# baseline, then the two held-out sets with the router (counted only), then the run labels of the development runs
# and the checks. Run from the experiment folder:
#     nohup bash 9.training-round-8/run_step2.sh > 9.training-round-8/run_step2.out 2>&1
#
# Command Breakdown:
# set -uo pipefail             -> stop at an unset variable; a failure inside a pipe counts as a failure
# PY / T9                      -> the experiment venv (reports) and the router-test venv (simulator and router)
# MUJOCO_GL=egl                -> off-screen rendering
# HF_HOME, HUGGINGFACE_HUB_CACHE -> the Hugging Face cache on the data drive, where the router model is stored
# step <name> <command...>     -> run one step, log its start, end and status to logs/<name>.out
# 1. generate_v8.py trial2      -> 40 single-cube variants on training scenes (strong twist setups, gate fix)
#    check_repeats.py, trial_report_v8.py -> repeats fired; the fixed pass rules (trial/report_trial2.md)
# 2. generate_v8.py heldout_synth -> 90 two-cube variants with synthetic layouts on episodes 98 to 100 (closed set)
#    count_closed.py            -> counts only (closed/counts_heldout_synth.md)
# 3. generate_v8.py heldout_final -> 96 variants on the final pool, episodes 101 to 130 (closed set)
#    count_closed.py            -> counts only (closed/counts_heldout_final.md)
# 4. run_labels.py              -> one label per training and validation run, trial 2 included (labels/)
#    checks/run_checks.py       -> the round 8 checks
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
R=9.training-round-8
L=$R/logs
mkdir -p $L
START=$(date +%s)
echo "round 8 step 2 start $(date -Iseconds)"

step() {
  local name=$1; shift
  echo "[$(date +%T)] $name: start"
  "$@" > $L/$name.out 2>&1
  local rc=$?
  echo "[$(date +%T)] $name: exit $rc"
  return $rc
}

step trial2_generate $T9 $R/generate_v8.py --manifest trial2 || exit 1
step trial2_repeats $PY $R/check_repeats.py --manifest trial2
cat $L/trial2_repeats.out
step trial2_report $PY $R/trial_report_v8.py --manifest trial2
cat $L/trial2_report.out
step heldout_synth_generate $T9 $R/generate_v8.py --manifest heldout_synth
step heldout_synth_counts $PY $R/count_closed.py --manifest heldout_synth
tail -n 1 $L/heldout_synth_counts.out
step heldout_final_generate $T9 $R/generate_v8.py --manifest heldout_final
step heldout_final_counts $PY $R/count_closed.py --manifest heldout_final
tail -n 1 $L/heldout_final_counts.out
step labels $PY $R/run_labels.py --name development --splits train val
head -n 3 $L/labels.out
step checks $PY $R/checks/run_checks.py
tail -n 3 $L/checks.out
echo "round 8 step 2 end $(date -Iseconds), $(( ($(date +%s) - START) / 60 )) min"
