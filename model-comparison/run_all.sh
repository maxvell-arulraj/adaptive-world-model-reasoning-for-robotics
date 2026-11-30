#!/usr/bin/env bash
# The lanes of the comparison, one after the other (each lane: one process, models loaded once):
#   1. continuous policy (CPU, a few minutes), 2. router + adaptive (OpenJev router, gate, LeWM branch),
#   3. fast LeWM + CEM, 4. LeWM + CEM.
# One job at a time keeps the step times free of GPU and CPU sharing. A lane that dies (memory cap, crash, a fast
# LeWM server that stops answering) or that has runs which raised exits with a non-zero code and is started again up
# to 2 more times; finished runs are skipped (run_compare.py checks summary.json).
#
#   setsid nohup systemd-run --user --scope --slice=policy.slice -p MemoryMax=8G -p MemorySwapMax=0 bash run_all.sh >> logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"
V=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
mkdir -p logs
for lane in "continuous" "router adaptive" "fast_lewm" "lewm"; do
  name=${lane// /_}
  for try in 1 2 3; do
    echo "[$(date +%H:%M:%S)] lane $lane, try $try" | tee -a logs/lane_${name}.log
    $V run_compare.py --models $lane >> logs/lane_${name}.log 2>&1
    code=$?
    echo "[$(date +%H:%M:%S)] lane $lane exit $code" | tee -a logs/lane_${name}.log
    [ $code -eq 0 ] && break
  done
done
echo "[$(date +%H:%M:%S)] all lanes done"
