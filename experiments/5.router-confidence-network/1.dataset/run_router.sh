#!/usr/bin/env bash
# Router answers for the confidence-network dataset.
#
# Three chunks, each one run of the stage 8 replay script of the OpenJev experiment (flat next-action
# question, then the movement questions, shared_prefix, microbatch 8). The replay script writes its log and
# its per-step JSON into its own folder; each chunk's files are moved here afterwards under
# replay_<chunk>_<stamp>.{log,json}. Chunk a: episodes 42 and 51 to 70 (the test episodes, re-asked on the
# final texts so that one file replaces the three stage 8 runs). Chunk b: episodes 0 to 41. Chunk c:
# episodes 43 to 50 and 71 to 97. Episodes 98 to 100 are never asked here: they are the new episodes of the
# stage 10 closed loop.
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"     # repository root, three levels above this script
E=$ROOT/experiments/2.system-1-model-router-openjev
S8=$E/tests/8.test_episode_replay
OUT=$ROOT/experiments/5.router-confidence-network/1.dataset/router
REC=$ROOT/experiments/5.router-confidence-network/1.dataset/records
mkdir -p "$OUT"
cd "$E" || exit 1

run_chunk() {
  local name=$1; shift
  local start; start=$(date '+%Y-%m-%d %H:%M:%S')
  echo "[$(date '+%H:%M:%S')] chunk $name: $# record files"
  .venv/bin/python tests/8.test_episode_replay/test_episode_replay.py --records "$@" > "$OUT/replay_${name}.out" 2>&1
  local status=$?
  local f base
  for f in $(find "$S8" -maxdepth 1 -name 'test_episode_replay_*' -newermt "$start"); do
    base=$(basename "$f")
    mv "$f" "$OUT/replay_${name}_${base#test_episode_replay_}"
  done
  echo "[$(date '+%H:%M:%S')] chunk $name done, exit $status"
}

run_chunk a "$S8/episode-42_steps.json" "$S8"/holdout/episode-{51..70}_steps.json
run_chunk b "$REC"/episode-{0..41}_steps.json
run_chunk c "$S8"/holdout/episode-{43..50}_steps.json "$REC"/episode-{71..97}_steps.json
echo "[$(date '+%H:%M:%S')] all chunks done"
