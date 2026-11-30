#!/usr/bin/env bash
# Rounds 3 and 4 after the generation: dataset, audit, checks, training (three seeds per primary configuration, the
# diagnostic rule-flag run, the hand-summary baseline, a validation-only history-length comparison), evaluation on the
# validation, test and final splits for both targets, and the summary tables. About 1 to 2 hours on the GPU (the
# networks are small; most of the time is the 200-epoch budget with early stopping). Every step is skipped when its
# output exists, so the script can be started again.
#   bash 4.training-round-3/run_training.sh            -> dataset v3 (from runs/), everything
#   bash 4.training-round-3/run_training.sh v3 build   -> only the dataset and the audit (to inspect before training)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NET=$(dirname "$HERE")
PY=$NET/.venv/bin/python
NAME=${1:-v3}
STAGE=${2:-all}
DATA=$HERE/dataset_$NAME.npz
R4=$NET/5.training-round-4
LOG=$HERE/run_training_$NAME.log
cd "$NET" || exit 1
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

if [ ! -f "$DATA" ]; then
  say "build dataset $NAME"
  "$PY" 4.training-round-3/build_dataset_v3.py --name "$NAME" --runs-dir 4.training-round-3/runs > "$HERE/build_dataset_${NAME}.out" 2>&1 || { say "build failed"; exit 1; }
fi
if [ ! -f "$HERE/audits/label_audit_$NAME.md" ]; then
  say "audit labels $NAME"
  "$PY" 4.training-round-3/audit_labels.py --name "$NAME" --runs-dir 4.training-round-3/runs > "$HERE/audit_${NAME}.out" 2>&1 || say "audit failed"
fi
say "checks"
"$PY" 4.training-round-3/checks/run_checks.py --dataset "$DATA" --manifest "$NAME" > "$HERE/checks_${NAME}.out" 2>&1 && say "checks passed" || say "CHECKS FAILED: see checks_${NAME}.out"
[ "$STAGE" = build ] && { say "build stage done"; exit 0; }

train_r3() {   # name, extra args...
  local name=$1; shift
  if compgen -G "$HERE/train_runs/*_${name}_seed*" > /dev/null && [ "$(ls -d "$HERE"/train_runs/*_"${name}"_seed* | wc -l)" -ge "${SEEDS_WANTED:-3}" ]; then
    say "skip $name (runs exist)"; return; fi
  for s in $(seq 0 $(( ${SEEDS_WANTED:-3} - 1 ))); do
    if compgen -G "$HERE/train_runs/*_${name}_seed$s" > /dev/null; then continue; fi
    say "train round 3 $name seed $s $*"
    "$PY" 4.training-round-3/train_r3.py --dataset "$DATA" --name "$name" --seed "$s" "$@" > "$HERE/train_${name}_seed$s.out" 2>&1 || say "train $name seed $s failed"
  done
}
train_r4() {   # name, extra args...
  local name=$1; shift
  for s in $(seq 0 $(( ${SEEDS_WANTED:-3} - 1 ))); do
    if compgen -G "$R4/train_runs/*_${name}_seed$s" > /dev/null; then continue; fi
    say "train round 4 $name seed $s $*"
    "$PY" 5.training-round-4/train_gru.py --dataset "$DATA" --name "$name" --seed "$s" "$@" > "$R4/train_${name}_seed$s.out" 2>&1 || say "train $name seed $s failed"
  done
}
SEEDS_WANTED=3 train_r3 r3 --model mlp --target outcome
SEEDS_WANTED=3 train_r3 r3hist --model mlp_hist --target outcome
SEEDS_WANTED=1 train_r3 r3rule --model mlp --target rule_flag
SEEDS_WANTED=3 train_r4 r4 --history-len 16 --gru-hidden 32
SEEDS_WANTED=1 train_r4 r4h8 --history-len 8 --gru-hidden 32
SEEDS_WANTED=1 train_r4 r4h32 --history-len 32 --gru-hidden 32
SEEDS_WANTED=1 train_r4 r4rule --history-len 16 --gru-hidden 32 --target rule_flag

mkdir -p "$HERE/evaluation"
LEGACY=$NET/3.training-round-2/train_runs/20261103-014623_v2
for split in val test final; do
  for target in outcome rule_flag; do
    out=$HERE/evaluation/${split}_${target}
    if [ -f "$out.json" ]; then continue; fi
    say "evaluate $split $target"
    if [ "$target" = outcome ]; then
      runs=("$HERE"/train_runs/*_r3_seed* "$HERE"/train_runs/*_r3hist_seed* "$R4"/train_runs/*_r4_seed* "$R4"/train_runs/*_r4h8_seed* "$R4"/train_runs/*_r4h32_seed*)
    else
      runs=("$HERE"/train_runs/*_r3rule_seed* "$R4"/train_runs/*_r4rule_seed* "$HERE"/train_runs/*_r3_seed0 "$R4"/train_runs/*_r4_seed0)
    fi
    "$PY" 4.training-round-3/evaluate.py --dataset "$DATA" --split "$split" --target "$target" --runs "${runs[@]}" --legacy "$LEGACY" --out "$out" > "$HERE/evaluation/${split}_${target}.out" 2>&1 || say "evaluate $split $target failed"
  done
done
"$PY" 4.training-round-3/summarize_evaluations.py --files "$HERE"/evaluation/*.json --out "$HERE/evaluation/summary.md" >> "$LOG" 2>&1
say "all done"
