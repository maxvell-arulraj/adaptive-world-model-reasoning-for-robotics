#!/usr/bin/env bash
# A chain of closed-loop runs of the adaptive reasoning system, one after the other (the router needs the GPU,
# about 4.3 GB of it, so runs never overlap). Each line of the chain file is the argument list of one run_adaptive.py
# call; empty lines and lines starting with # are skipped. Logs: logs/chain_<name>.log (one line per run, exit code,
# peak memory) and logs/chain_<name>.out (the output of every run).
#   bash run_chain.sh <chain file> <name>
# Launch inside the shared memory slice, detached (see README.md, "Memory"):
#   setsid nohup systemd-run --user --scope --slice=policy.slice -p MemoryMax=6G -p MemorySwapMax=0 bash run_chain.sh chains/smoke.txt smoke > /dev/null 2>&1 &
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
CHAIN=$1
NAME=$2
LOG=$HERE/logs/chain_${NAME}.log
OUT=$HERE/logs/chain_${NAME}.out
mkdir -p "$HERE/logs"
export MUJOCO_GL=egl
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
cd "$HERE" || exit 1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] chain $NAME from $CHAIN" | tee -a "$LOG"
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  echo "[$(date '+%H:%M:%S')] run_adaptive.py $line" | tee -a "$LOG"
  # shellcheck disable=SC2086
  /usr/bin/time -f "peak RSS %M KB, %e s" -a -o "$LOG" "$PY" -u run_adaptive.py --quiet $line >> "$OUT" 2>&1
  echo "[$(date '+%H:%M:%S')] exit $?" | tee -a "$LOG"
done < "$CHAIN"
echo "[$(date '+%H:%M:%S')] chain $NAME done" | tee -a "$LOG"
