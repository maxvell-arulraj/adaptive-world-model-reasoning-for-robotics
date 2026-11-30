#!/usr/bin/env bash
# Round 9, one batch of the overnight generation (2026-11-13 to 2026-11-14): a manifest whose every setup reaches the
# hand-over in a dry run, the router runs (no new run starts after the stop time), then the per-run labels of the
# splits the batch touched. Run from the experiment folder:
#     nohup bash 10.training-round-9/run_night_batch.sh <name> <batch> <stop epoch> <label name> <label splits> -- <make_manifest_v9 options>
#
# Command Breakdown:
# set -uo pipefail             -> stop at an unset variable; a failure inside a pipe counts as a failure
# PY / T9                      -> the experiment venv (manifest, labels) and the router-test venv (simulator and router)
# MUJOCO_GL=egl                -> off-screen rendering
# HF_HOME, HUGGINGFACE_HUB_CACHE -> the Hugging Face cache on the data drive, where the router model is stored
# <name> <batch>               -> manifest name and batch id (unique per batch)
# <stop epoch>                 -> epoch seconds after which generate_v9.py starts no new run (06:00 on 2026-11-14)
# <label name> <label splits>  -> run_labels.py output name and splits, e.g. "development" "train val"; a label name
#                                 starting with "test" or "heldout" adds --open-held-out (counts for the balancing)
# 1. prepare_manifest.py       -> manifest + dry runs until every variant reaches the hand-over
# 2. generate_v9.py            -> the router runs, logged to logs/<name>_generate.out
# 3. run_labels.py             -> the per-run labels (labels/run_labels_<label name>.csv)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
R=10.training-round-9
L=$R/logs
mkdir -p $L
NAME=$1; BATCH=$2; STOP=$3; LNAME=$4; LSPLITS=$5; shift 5
[ "${1:-}" = "--" ] && shift
OPEN=""
case "$LNAME" in test*|heldout*) OPEN="--open-held-out" ;; esac
START=$(date +%s)
echo "night batch $NAME (batch $BATCH) start $(date -Iseconds), stop at $(date -d @$STOP -Iseconds)"

step() {
  local name=$1; shift
  echo "[$(date +%T)] $name: start"
  "$@" > $L/$name.out 2>&1
  local rc=$?
  echo "[$(date +%T)] $name: exit $rc"
  return $rc
}

step ${NAME}_prepare $PY $R/prepare_manifest.py --name $NAME --batch $BATCH "$@" || exit 1
tail -n 2 $L/${NAME}_prepare.out
step ${NAME}_generate $T9 $R/generate_v9.py --manifest $NAME --stop-at $STOP || exit 1
tail -n 1 $L/${NAME}_generate.out
step ${NAME}_labels $PY $R/run_labels.py --name $LNAME --splits $LSPLITS $OPEN
if grep -q '"split": "test"' $R/manifest/manifest_${NAME}.json; then      # test runs too: their counts for the balancing
  step ${NAME}_labels_test $PY $R/run_labels.py --name test --splits test --open-held-out
fi
echo "night batch $NAME end $(date -Iseconds), $(( ($(date +%s) - START) / 60 )) min"
