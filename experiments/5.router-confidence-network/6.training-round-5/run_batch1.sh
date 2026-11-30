#!/usr/bin/env bash
# Batch 1 of round 5 (development splits only: train and val). Run from the experiment folder:
#     bash 6.training-round-5/run_batch1.sh > 6.training-round-5/run_batch1.out 2>&1
#
# Command Breakdown:
# set -euo pipefail                 -> stop at the first failing command, at an unset variable, or at a failure inside a pipe
# PY / T9                           -> the experiment venv (manifest, pure Python) and the router-test venv (simulator and router)
# make_variant_manifest.py          -> the deterministic manifest; --exclude-manifests keeps new families off the pilot episodes
#                                      where the pool allows; --rejected bans episodes on which a setup did not reach the hand-over
#   batch1a (core)                  -> the five families that produced problems in the second pilot, levels mild, moderate and
#                                      severe, two replicates each: 5 template families per mechanism in train, 2 in val
#   batch1b (successful coverage)   -> five milder families with the nominal level, for comparable successful trajectories of
#                                      the tracked phases: 3 template families per mechanism in train, 2 in val
# generate_variants.py --dry-run    -> every setup with the rule policy and no model (minutes); writes manifest/rejected_<name>.json
# second make_variant_manifest.py   -> the same manifest again with the rejected episodes banned (other families unchanged)
# generate_variants.py              -> the variants with the router on the GPU (about 0.55 minutes each), resumable
# summarize_variants.py             -> coverage/batch1.md and .json over the pilots and batch 1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl
R=6.training-round-5

core="drift_aligned_descent stack_release_offset pad_edge_grasp corner_grasp offcentre_close"
soft="repeated_closes drop_during_carry loosened_grip_lift push_during_descent interrupted_release"

make_a() { $PY $R/make_variant_manifest.py --name batch1a --batch 2 --splits train val --families-per-mechanism 5 2 --levels 1 2 3 --replicates 2 \
             --mechanisms $core --exclude-manifests pilot pilot2 --rejected "$@"; }
make_b() { $PY $R/make_variant_manifest.py --name batch1b --batch 3 --splits train val --families-per-mechanism 3 2 --levels 0 1 2 \
             --mechanisms $soft --exclude-manifests pilot pilot2 --rejected "$@"; }

make_a rejected_pilot.json
$T9 $R/generate_variants.py --manifest batch1a --dry-run --quiet | grep -E "did not reach|done:"
make_a rejected_pilot.json rejected_batch1a.json
make_b rejected_pilot.json
$T9 $R/generate_variants.py --manifest batch1b --dry-run --quiet | grep -E "did not reach|done:"
make_b rejected_pilot.json rejected_batch1b.json

$T9 $R/generate_variants.py --manifest batch1a --quiet | grep -vi warning
$T9 $R/generate_variants.py --manifest batch1b --quiet | grep -vi warning
$PY $R/summarize_variants.py --manifests pilot pilot2 batch1a batch1b --name batch1
