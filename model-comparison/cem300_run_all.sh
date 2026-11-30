#!/usr/bin/env bash
# Adaptive reasoning system with the upstream LeWM CEM search (300 samples / top 30 instead of 900 / top 90 of design v3), so
# that every world-model planner of the comparison uses the same search size. Everything goes to cem300/:
#   1. cem300/runs/adaptive: the 64 design v3 runs without a hand-over are linked (nothing in them depends on the
#      planner); the 20 scenes with a hand-over run again with CEM 300 and shorter step caps (160 one cube, 250 two);
#   2. cem300/replay: two-cube replay tasks from these runs (replay_tasks.py), world-model results of unchanged tasks
#      reused (cem300_reuse.py), then the check, LeWM and fast LeWM lanes on the other tasks (replay_eval.py);
#   3. tables: replay_analyse.py (cem300/replay/results) and cem300_analyse.py (cem300/results).
# One job at a time (timings free of GPU and CPU sharing); a step that fails is tried up to 2 more times (finished
# runs and tasks are skipped).
#
#   setsid nohup systemd-run --user --scope --slice=policy.slice -p MemoryMax=8G -p MemorySwapMax=0 bash cem300_run_all.sh >> cem300/logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"
V=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
C=cem300
HANDOVER="s0350-offcentre_close s0547-repeated_close s0679-early_close s0879-offcentre_close s1002-repeated_close s1252-offcentre_close
s1478-early_close s1788-repeated_close s2190-repeated_close t2210-2211 t2234-2235 t2258-2259 t2322-2323 t2340-2341 t2370-2371 t2396-2397
t2410-2411 t2448-2449 t2462-2463 t2474-2475"
mkdir -p $C/logs $C/runs/adaptive
say() { echo "[$(date +%H:%M:%S)] $*"; }

for d in runs/adaptive/*/; do
  sid=$(basename "$d")
  case " $(echo $HANDOVER) " in
    *" $sid "*) ;;
    *) [ -e "$C/runs/adaptive/$sid" ] || ln -s "../../../runs/adaptive/$sid" "$C/runs/adaptive/$sid" ;;
  esac
done
say "linked $(find $C/runs/adaptive -maxdepth 1 -type l | wc -l) design v3 runs without a hand-over"

ok=0
for try in 1 2 3; do
  say "adaptive reasoning system CEM 300, try $try" | tee -a $C/logs/lane_adaptive.log
  $V run_compare.py --models adaptive --only $HANDOVER --out $C/runs --wm-samples 300 --wm-topk 30 --cap-single 160 --cap-two 250 \
    >> $C/logs/lane_adaptive.log 2>&1
  code=$?
  say "adaptive reasoning system CEM 300 exit $code" | tee -a $C/logs/lane_adaptive.log
  [ $code -eq 0 ] && { ok=1; break; }
done
[ $ok -eq 1 ] || { say "adaptive reasoning system runs failed, stop"; exit 1; }

export REPLAY_DIR=$C/replay REPLAY_SOURCE_RUNS=$C/runs/adaptive REPLAY_INTEGRATED_SAMPLES=300
say "replay tasks (two cubes)"
$V replay_tasks.py --kind two >> $C/logs/replay_tasks.log 2>&1 || { say "replay_tasks failed, stop"; exit 1; }
$V cem300_reuse.py 2>&1 | tee -a $C/logs/replay_reuse.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "cem300_reuse failed, stop"; exit 1; }
for lane in check lewm fast_lewm; do
  for try in 1 2 3; do
    say "replay lane $lane, try $try" | tee -a $C/logs/replay_$lane.log
    $V replay_eval.py --model $lane --kind two --out $C/replay/runs >> $C/logs/replay_$lane.log 2>&1
    code=$?
    say "replay lane $lane exit $code" | tee -a $C/logs/replay_$lane.log
    [ $code -eq 0 ] && break
  done
done
$V replay_analyse.py >> $C/logs/analyse.log 2>&1 && say "replay tables done"
unset REPLAY_DIR REPLAY_SOURCE_RUNS REPLAY_INTEGRATED_SAMPLES
$V cem300_analyse.py >> $C/logs/analyse.log 2>&1 && say "cem300 tables done"
say "all done"
