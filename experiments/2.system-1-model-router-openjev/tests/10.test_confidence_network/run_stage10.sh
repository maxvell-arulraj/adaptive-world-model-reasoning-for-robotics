#!/usr/bin/env bash
# Stage 10 chain for one training run of experiment 5: the single-cube setup on episode 99 and the two-cube
# setup on episodes 99 + 100, each with the router alone (shadow mode: the network judges but does not act),
# the router alone with the geometric yaw, and the router under the network (flag and yaw applied).
# Usage: bash run_stage10.sh <training run folder> <tag> [plain]
#   <training run folder>  a run of experiments/5.router-confidence-network (checkpoint_best.pt, scaler.json)
#   <tag>                  suffix of the run folders, for example v1 or v2
#   plain                  also run the two router-alone baselines (they do not depend on the network round)
# The router (OpenJev-4B, 4-bit) needs the GPU, so the runs are sequential; about 25 minutes with the baselines.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../9.test_closed_loop/.venv/bin/python
RUN=$1
TAG=$2
PLAIN=${3:-}
LOG=$HERE/stage10_${TAG}.log
export MUJOCO_GL=egl
cd "$HERE" || exit 1
one() {
  local setup=$1; shift
  echo "[$(date '+%H:%M:%S')] setup $setup: $*" | tee -a "$LOG"
  if [ "$setup" = 1 ]; then
    "$PY" 1.classic_episode_setup/closed_loop_net.py --episode 99 "$@" >> "$HERE/stage10_${TAG}.out" 2>&1
  else
    "$PY" 2.extended_episode_setup/stack_two_cubes_net.py --episode 99 --cube2-episode 100 "$@" >> "$HERE/stage10_${TAG}.out" 2>&1
  fi
  echo "[$(date '+%H:%M:%S')] setup $setup done, exit $?" | tee -a "$LOG"
}
for setup in 1 2; do
  if [ "$PLAIN" = plain ]; then
    one "$setup" --policy openjev --run "$RUN" --tag "$TAG"
    one "$setup" --policy openjev --run "$RUN" --yaw geometric --tag "$TAG"
  fi
  one "$setup" --policy openjev_net --run "$RUN" --tag "$TAG"
done
echo "[$(date '+%H:%M:%S')] chain $TAG done" | tee -a "$LOG"
