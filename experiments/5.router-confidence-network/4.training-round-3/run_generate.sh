#!/usr/bin/env bash
# Round 3 generation: every rollout of the manifest, split by split, resumable. The router (OpenJev-4B, 4-bit) holds
# the GPU for the whole run (about 0.95 steps per second, 75 s per rollout: 11 to 13 hours for the 540 rollouts of
# manifest_v3.json), so the GPU must be free of other router processes. A rollout whose JSON exists is skipped, so the
# script can be started again after an interruption; failures are logged to runs/failed_runs.jsonl and do not stop it.
#   bash 4.training-round-3/run_generate.sh                -> manifest v3, splits train val test final
#   bash 4.training-round-3/run_generate.sh v3 test final  -> one manifest, chosen splits
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NET=$(dirname "$HERE")
ROOT=$(cd "$NET/../.." && pwd)
PY=$ROOT/experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
MANIFEST=${1:-v3}
shift || true
SPLITS=("$@")
[ ${#SPLITS[@]} -eq 0 ] && SPLITS=(train val test final)
LOG=$HERE/run_generate.log
export MUJOCO_GL=egl
# OpenJev-4B is in ~/.cache/huggingface; the editor environment points both variables to /mnt/data/huggingface
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
cd "$NET" || exit 1
for split in "${SPLITS[@]}"; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] manifest $MANIFEST split $split" | tee -a "$LOG"
  "$PY" 4.training-round-3/generate_rollouts.py --manifest "$MANIFEST" --splits "$split" --quiet >> "$HERE/generate_${MANIFEST}_${split}.out" 2>&1
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] split $split done, exit $?" | tee -a "$LOG"
done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] all splits done" | tee -a "$LOG"
