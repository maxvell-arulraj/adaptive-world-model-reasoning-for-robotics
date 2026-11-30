# Round 3: an outcome-based intervention target on the stage 13 loop

Rounds 1 and 2 trained the flag on a rule-disagreement label from replayed episodes. Round 3 runs the router in closed
loop with the stage 13 setup of the OpenJev tests (step options 0.5 and 2 cm, wording `two_options`, lift and carry at
12 cm, rule margin), injects disturbances, and generates every rollout from a seeded manifest with a resumable
generator. The primary target becomes an outcome-based **intervention proxy**: does the evidence after a decision show progress or recovery
under router continuation (0), or persistent ineffective behaviour (1)? The current-state MLP is retrained on feature
schema v3 (71 features, [confidence_net.py](../confidence_net.py)), and a fresh pool of episodes 101 to 130, never used
before, forms a separate `final` split. [Round 4](../5.training-round-4/README.md) adds a GRU memory on the same data.

## Design

* **Rollouts.** One cube, or two cubes stacked on one target. The router (OpenJev-4B, 4-bit) is asked at every step;
  the executed action comes from the driver (`router` or the `rules` policy of test 8), an active injection, or the
  rule stand-in of the [test 14](../../2.system-1-model-router-openjev/tests/14.test_intervention_network/README.md)
  closed loop, and its source is stored. A settling check at the end records stable completion.
* **Injections** (severity mild, moderate or severe; a plan holds none, one or two): `early_close` (push, then a close
  that starts too high), `offcentre_close` (push at the close), `drop` (fingers open during the carry), `nudge_cube`
  (cube moved 1 to 3 cm during the approach), `target_offset` (carried cube pushed as the descent starts),
  `descent_drift` (carried cube drifts while lowered), `repeated_close` (several failed closes).
* **Manifest and splits.** `manifest/manifest_v3.json` (seed 0): 500 rollouts over the train, validation and test pools
  (0.65 / 0.15 / 0.20) and 40 on the final pool; 20 % two-cube scenes, 70 % router-driven, 70 % with the geometric yaw
  command. Pools: train episodes 0 to 41 and 71 to 89, validation 42 to 50 and 90 to 97, test 51 to 70, final 101 to
  130; a two-cube scene stays in one pool; episodes 98 to 100 are kept for the closed loops. `manifest_pilot.json`: 12 rollouts.
* **Labels** ([LABELS_v3.md](LABELS_v3.md), spec v3.1). The next H = 16 router-executed steps after a decision (cut at
  the first injected, rules or stand-in step) decide its label: progress against the best stage and measures since the
  last reset, or a stable completion, gives 0; a full horizon without progress, a commanded release while carrying, or
  no progress up to a stall or the step cap gives 1; anything else is masked. The rule flag stays a diagnostic target.

## Scripts

| Script | Role |
|---|---|
| `rollout_loop.py` | one rollout on the stage 13 loop: scenes, drivers, injections, settling check, monitor hook (test 14) |
| `make_manifest.py`, `prepare_episodes.py` | the deterministic rollout manifest; perception JSON and expert records of dataset episodes |
| `generate_rollouts.py`, `run_generate.sh` | resumable generation, one JSON and log per rollout; the shell script runs every split of a manifest |
| `labels_v3.py`, `build_dataset_v3.py`, `audit_labels.py` | stages, progress, outcome and rule labels; one dataset row per decision plus the step sequences of round 4; a label audit with a horizon sweep |
| `train_r3.py`, `run_training.sh` | training for rounds 3 and 4 (`mlp`, `mlp_hist` with four hand-made history summaries, `gru`; threshold chosen on validation: recall 0.9, else F2); the full chain from dataset to evaluation |
| `evaluate.py`, `summarize_evaluations.py` | every method on identical rows (baselines: logistic regression, rule flag, progress monitor, round 2 network); one summary table |
| `checks/run_checks.py`, `checks/check_monitor_loop.py` | focused unit checks; a simulator check of the monitor hook |

## How to run

All commands run from the experiment folder. Generation needs the expert records (Setup in the
[experiment README](../README.md)), the simulator venv and the router on the GPU.

```bash
# Command Breakdown:
# MUJOCO_GL=egl                               -> off-screen MuJoCo rendering
# ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python   -> the simulator venv of the OpenJev tests
# 4.training-round-3/generate_rollouts.py     -> runs the rollouts of a manifest, one JSON and log per rollout
#   --manifest pilot                          -> the tracked 12-rollout pilot manifest (manifest/manifest_pilot.json)
#   --rules-only --limit 4                    -> dry run: the rules drive, no model is loaded, at most 4 rollouts (seconds)
#   --out-dir 4.training-round-3/pilot/runs   -> keeps the dry run out of runs/ (the pilot reuses the v3 rollout ids)
# bash 4.training-round-3/run_generate.sh     -> the 540 rollouts of manifest v3 into runs/, split by split; a restart skips
#                                                finished rollouts (router on the GPU, about 11 to 13 hours)
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 4.training-round-3/generate_rollouts.py --manifest pilot --rules-only --limit 4 --out-dir 4.training-round-3/pilot/runs
bash 4.training-round-3/run_generate.sh
```

```bash
# Command Breakdown:
# .venv/bin/python 4.training-round-3/checks/run_checks.py   -> 11 focused checks that need only the tracked files; 6
#                                                data-dependent ones also run when --dataset, --manifest v3 and --runs are given
# bash 4.training-round-3/run_training.sh     -> dataset_v3 (default name v3), label audit, checks, every training run of
#                                                rounds 3 and 4, evaluation of three splits and both targets (1 to 2 GPU hours)
# .venv/bin/python 4.training-round-3/evaluate.py   -> scores every method on the same rows of one split
#   --dataset 4.training-round-3/dataset_v3.npz     -> the dataset built from the rollouts
#   --split test                              -> the split to score (val, test or final); --target defaults to outcome
#   --runs 4.training-round-3/train_runs/*_r3_seed* -> the trained run folders to compare (here every round 3 seed)
#   --out 4.training-round-3/evaluation/test  -> report prefix: <out>.json and <out>.md
.venv/bin/python 4.training-round-3/checks/run_checks.py
bash 4.training-round-3/run_training.sh
.venv/bin/python 4.training-round-3/evaluate.py --dataset 4.training-round-3/dataset_v3.npz --split test --runs 4.training-round-3/train_runs/*_r3_seed* --out 4.training-round-3/evaluation/test
```

`run_training.sh` also scores the round 2 network (`--legacy`, `LEGACY` in the script), a git-ignored output of
[round 2](../3.training-round-2/README.md) that has to be retrained first; the `evaluate.py` call above does not need it.

## Outputs

All outputs are git-ignored and recreated by the commands above: `runs/<split>/<id>/` (with `generation.log`),
`pilot/runs/`, `episodes/`, `dataset_v3.{npz,csv}` with `dataset_v3_summary.json`, `audits/label_audit_v3.md`,
`train_runs/` (config, scalers, checkpoints, telemetry, calibration), `evaluation/` and the `*.log` / `*.out` files.
The round 5 checks also read this round's rollouts and dataset. Results of the round: [../RESULTS.md](../RESULTS.md).
