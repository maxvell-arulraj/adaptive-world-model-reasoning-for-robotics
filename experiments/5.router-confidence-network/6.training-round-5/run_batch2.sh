#!/usr/bin/env bash
# Batch 2 of round 5 (development splits only), aimed at grasping, lifting, carrying and releasing; no placement family.
# Run from the experiment folder:
#     bash 6.training-round-5/run_batch2.sh > 6.training-round-5/run_batch2.out 2>&1
#
# Command Breakdown:
# set -euo pipefail                 -> stop at the first failing command, at an unset variable, or at a failure inside a pipe
# make_variant_manifest.py          -> manifest batch2: six mechanisms, 4 template families each in train and 3 in val, levels mild,
#                                      moderate and severe, two replicates; earlier manifests are excluded first so that new
#                                      families use new episodes where the pool allows; rejected episodes are banned
# generate_variants.py --dry-run    -> every setup with the rule policy and no model; writes manifest/rejected_batch2.json
# second make_variant_manifest.py   -> the same manifest with the rejected episodes banned
# generate_variants.py              -> the variants with the router on the GPU, resumable
# summarize_variants.py             -> coverage/batch2.md and .json over all manifests so far
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T9=../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl
R=6.training-round-5
mech="stack_release_offset pad_edge_grasp corner_grasp weak_grasp_carry pad_edge_grasp_stack corner_grasp_stack"
make() { $PY $R/make_variant_manifest.py --name batch2 --batch 4 --splits train val --families-per-mechanism 4 3 --levels 1 2 3 --replicates 2 \
           --mechanisms $mech --exclude-manifests pilot pilot2 batch1a batch1b --rejected "$@"; }
make rejected_pilot.json rejected_batch1a.json rejected_batch1b.json
$T9 $R/generate_variants.py --manifest batch2 --dry-run --quiet | grep -E "did not reach|done:"
make rejected_pilot.json rejected_batch1a.json rejected_batch1b.json rejected_batch2.json
$T9 $R/generate_variants.py --manifest batch2 --quiet | grep -vi warning
$PY $R/summarize_variants.py --manifests pilot pilot2 batch1a batch1b batch2 --name batch2
