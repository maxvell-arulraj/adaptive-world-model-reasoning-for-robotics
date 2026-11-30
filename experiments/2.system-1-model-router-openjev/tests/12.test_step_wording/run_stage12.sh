#!/usr/bin/env bash
# Test 12: the 11 scenes of test 11 with the question wording of each variant given as argument (default: two_options),
# for the rule policy and the router. Setup 1: episodes 42, 51 to 54 and 99. Setup 2: the five scenes of test 9. After
# each router run of setup 2, the replay of test 9 lifts the gripper clear and checks that the stack stands. A run that
# already exists is skipped, so the script can be started again. Frames are kept for the router runs. The router needs
# the GPU, so the runs are sequential; about 30 minutes per variant.
#
#   bash run_stage12.sh                  -> variant two_options
#   bash run_stage12.sh two_options both -> several variants, one after the other
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../9.test_closed_loop/.venv/bin/python
REPLAY=$HERE/../9.test_closed_loop/2.extended_episode_setup/replay_run.py
LOG=$HERE/run_stage12.log
OUT=$HERE/run_stage12.out
export MUJOCO_GL=egl
# OpenJev-4B is in ~/.cache/huggingface; the editor environment points both variables to /mnt/data/huggingface
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
cd "$HERE" || exit 1
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(two_options)

run_one() {   # setup, name pattern, variant, policy, script arguments
  local setup=$1 name=$2 variant=$3 policy=$4; shift 4
  local dir script images=() runs
  if [ "$setup" = 1 ]; then dir=1.classic_episode_setup; script=closed_loop_wording.py
  else dir=2.extended_episode_setup; script=stack_two_cubes_wording.py; fi
  runs=$dir/runs/wording-$variant
  if compgen -G "$runs/*_${name}_${policy}/*_${name}_${policy}.json" > /dev/null; then
    echo "[$(date '+%H:%M:%S')] skip setup $setup $name $variant $policy: already run" | tee -a "$LOG"
    return
  fi
  if [ "$policy" != openjev ]; then images=(--no-images); fi
  echo "[$(date '+%H:%M:%S')] setup $setup $name $variant $policy" | tee -a "$LOG"
  "$PY" "$dir/$script" --variant "$variant" --policy "$policy" "${images[@]}" "$@" >> "$OUT" 2>&1
  echo "[$(date '+%H:%M:%S')] exit $?" | tee -a "$LOG"
  if [ "$setup" = 2 ] && [ "$policy" = openjev ]; then
    local run_dir json
    run_dir=$(ls -d "$runs"/*_"${name}"_"${policy}" | tail -n 1)   # the newest run of this scene: the one just written
    json=$run_dir/$(basename "$run_dir").json
    echo "[$(date '+%H:%M:%S')] replay $json" | tee -a "$LOG"
    "$PY" "$REPLAY" "$json" >> "$OUT" 2>&1
    echo "[$(date '+%H:%M:%S')] exit $?" | tee -a "$LOG"
  fi
}

for variant in "${VARIANTS[@]}"; do
  for policy in rules openjev; do
    for ep in 42 51 52 53 54 99; do
      run_one 1 "episode-$ep" "$variant" "$policy" --episode "$ep"
    done
    for pair in "42 43" "51 52" "53 56" "54 55" "57 58"; do
      set -- $pair
      run_one 2 "episodes-$1-$2" "$variant" "$policy" --episode "$1" --cube2-episode "$2"
    done
  done
done
echo "[$(date '+%H:%M:%S')] all runs done" | tee -a "$LOG"
