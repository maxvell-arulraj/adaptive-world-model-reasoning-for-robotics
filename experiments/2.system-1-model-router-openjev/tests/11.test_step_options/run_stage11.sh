#!/usr/bin/env bash
# Test 11: every scene with the step options of test 9 (1, 2, 5, 10, 20 cm) and the new ones (0.5, 1, 2 cm), for the rule
# policy and the router. Setup 1: episode 42 (the reference of test 9), episodes 51 to 54 (replay holdout) and episode 99
# (the episode of test 10 where the router gets trapped). Setup 2: the five scenes of test 9. A run that already exists is
# skipped, so the script can be started again. Frames are kept for the router runs with the new options only. The router
# needs the GPU, so the runs are sequential; about 1 hour.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../9.test_closed_loop/.venv/bin/python
LOG=$HERE/run_stage11.log
export MUJOCO_GL=egl
cd "$HERE" || exit 1
declare -A FOLDER=([new]=ladder-0.5-1-2 [stage9]=ladder-1-2-5-10-20)

run_one() {   # setup, name pattern, ladder, policy, script arguments
  local setup=$1 name=$2 ladder=$3 policy=$4; shift 4
  local dir script images=()
  if [ "$setup" = 1 ]; then dir=1.classic_episode_setup; script=closed_loop_steps.py
  else dir=2.extended_episode_setup; script=stack_two_cubes_steps.py; fi
  if compgen -G "$dir/runs/${FOLDER[$ladder]}/*_${name}_${policy}" > /dev/null; then
    echo "[$(date '+%H:%M:%S')] skip setup $setup $name $ladder $policy: already run" | tee -a "$LOG"
    return
  fi
  if [ "$ladder" != new ] || [ "$policy" != openjev ]; then images=(--no-images); fi
  echo "[$(date '+%H:%M:%S')] setup $setup $name $ladder $policy" | tee -a "$LOG"
  "$PY" "$dir/$script" --ladder "$ladder" --policy "$policy" "${images[@]}" "$@" >> "$HERE/run_stage11.out" 2>&1
  echo "[$(date '+%H:%M:%S')] exit $?" | tee -a "$LOG"
}

for policy in rules openjev; do
  for ladder in stage9 new; do
    for ep in 42 51 52 53 54 99; do
      run_one 1 "episode-$ep" "$ladder" "$policy" --episode "$ep"
    done
    for pair in "42 43" "51 52" "53 56" "54 55" "57 58"; do
      set -- $pair
      run_one 2 "episodes-$1-$2" "$ladder" "$policy" --episode "$1" --cube2-episode "$2"
    done
  done
done
echo "[$(date '+%H:%M:%S')] all runs done" | tee -a "$LOG"
