#!/usr/bin/env bash
# Short-task replay evaluation: the lanes of one scene kind, one after the other (one process per lane, models loaded
# once): 1. check (restore + adaptive reasoning system actions reproduce every goal; no model), 2. LeWM + CEM,
# 3. fast LeWM + CEM. One job at a time keeps the timings free of GPU and CPU sharing. A lane that dies or has tasks
# that raised (or failed a check) exits with a non-zero code and is started again up to 2 more times; finished tasks
# are skipped (replay_eval.py checks the result file).
#
# Second argument (optional): the CEM seed. 42 (default, the seed of both original configs) writes to replay/runs/;
# another seed writes to replay/runs_seed<seed>/ and skips the check lane (seed-robustness diagnostic).
#
#   setsid nohup systemd-run --user --scope --slice=policy.slice -p MemoryMax=6G -p MemorySwapMax=0 bash replay_run_all.sh single >> replay/logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"
KIND=${1:?usage: replay_run_all.sh single|two [seed]}
SEED=${2:-42}
V=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl
mkdir -p replay/logs
if [ "$SEED" = "42" ]; then OUT=replay/runs; LANES="check lewm fast_lewm"; TAG=""; else OUT=replay/runs_seed$SEED; LANES="lewm fast_lewm"; TAG="_seed$SEED"; fi
for lane in $LANES; do
  for try in 1 2 3; do
    echo "[$(date +%H:%M:%S)] $KIND lane $lane seed $SEED, try $try" | tee -a replay/logs/lane_${KIND}_${lane}${TAG}.log
    $V replay_eval.py --model $lane --kind $KIND --seed $SEED --out $OUT >> replay/logs/lane_${KIND}_${lane}${TAG}.log 2>&1
    code=$?
    echo "[$(date +%H:%M:%S)] $KIND lane $lane seed $SEED exit $code" | tee -a replay/logs/lane_${KIND}_${lane}${TAG}.log
    [ $code -eq 0 ] && break
  done
done
echo "[$(date +%H:%M:%S)] $KIND seed $SEED: all lanes done"
