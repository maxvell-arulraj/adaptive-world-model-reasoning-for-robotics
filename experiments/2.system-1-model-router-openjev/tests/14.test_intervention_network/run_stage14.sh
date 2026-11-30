#!/usr/bin/env bash
# Test 14 chain for one training run of experiment 5 (round 3 or round 4): shadow mode first, then applied, on the
# closed-loop scenes that no training round ever saw: one cube on episodes 99, 101 and 102; two cubes on 99 + 100 and
# 103 + 104 (101 to 104 belong to the fresh final pool of round 3; the generated final-pool rollouts of those episodes
# are perturbed and labelled, these runs are plain closed-loop runs). The router needs the GPU, so the runs are
# sequential: about 2 minutes per single-cube run, 3 to 4 per two-cube run.
#   bash run_stage14.sh <training run folder> <tag> [shadow|apply|both]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../9.test_closed_loop/.venv/bin/python
RUN=$1
TAG=$2
MODES=${3:-both}
LOG=$HERE/stage14_${TAG}.log
export MUJOCO_GL=egl
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
cd "$HERE" || exit 1
one() {
  local setup=$1 mode=$2; shift 2
  echo "[$(date '+%H:%M:%S')] setup $setup $mode $*" | tee -a "$LOG"
  "$PY" closed_loop_r34.py --setup "$setup" --run "$RUN" --mode "$mode" --tag "$TAG" "$@" >> "$HERE/stage14_${TAG}.out" 2>&1
  echo "[$(date '+%H:%M:%S')] exit $?" | tee -a "$LOG"
}
for mode in shadow apply; do
  if [ "$MODES" != both ] && [ "$MODES" != "$mode" ]; then continue; fi
  for ep in 99 101 102; do one 1 "$mode" --episode "$ep"; done
  one 2 "$mode" --episode 99 --cube2-episode 100
  one 2 "$mode" --episode 103 --cube2-episode 104
done
echo "[$(date '+%H:%M:%S')] chain $TAG done" | tee -a "$LOG"
