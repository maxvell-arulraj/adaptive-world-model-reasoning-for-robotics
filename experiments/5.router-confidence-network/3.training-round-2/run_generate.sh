#!/usr/bin/env bash
# Perturbed replays for round 2: three pools of episodes, the plans early_close,drop and offcentre_close,drop
# alternating along each list. Train pool: 19 episodes of the round 1 training split. Validation pool: 5
# episodes of the round 1 validation split. Test pool: 7 episodes of the round 1 test split (they become the
# test_perturbed split). The router (OpenJev-4B, 4-bit) is asked at every visited state, so the GPU must be
# free of the other router runs. About 1 hour in total.
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"     # repository root, three levels above this script
NET=$ROOT/experiments/5.router-confidence-network
PY=$ROOT/experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
cd "$NET" || exit 1
export MUJOCO_GL=egl
run_pool() {
  local name=$1; shift
  echo "[$(date '+%H:%M:%S')] pool $name: episodes $*"
  "$PY" 3.training-round-2/generate_perturbed.py --episodes "$@" --plans early_close,drop offcentre_close,drop \
    > "3.training-round-2/generate_${name}.out" 2>&1
  echo "[$(date '+%H:%M:%S')] pool $name done, exit $?"
}
run_pool train 0 3 6 9 12 15 18 21 24 27 30 33 36 39 71 75 79 83 87
run_pool val 42 45 48 92 96
run_pool test 51 54 57 60 63 66 69
echo "[$(date '+%H:%M:%S')] all pools done"
