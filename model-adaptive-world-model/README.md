# Adaptive world model: System 1 router, confidence gate, LeWM + CEM

The adaptive reasoning system of the project, in closed loop on the OGBench cube task. At every step System 1 (the OpenJev-4B
router) proposes an action and a confidence gate scores it; inside the gate's scope, a score at or above the threshold
hands the next steps to the world-model branch (LeWM + CEM toward an expert goal frame).

```
 situation text ──► System 1: OpenJev-4B router (stage 13 questions) ──► proposal (next action, move, probabilities)
                                                                             │
 perception + proposal + last 16 steps + 4 summaries ──► confidence gate (round 9 network) ──► score
                                                                             │
                     score < threshold, or outside the gate's scope ──► ACCEPT ──► execute the router's action
                     score ≥ threshold, inside the scope            ──► REJECT ──► world-model branch:
                                                                                    LeWM + CEM toward a goal frame,
                                                                                    execute the first 5 planned steps,
                                                                                    then System 1 proposes again
                     3 plans in a row without a System 1 step       ──► next rejection overridden: 12 System 1 steps
```

Results: [RESULTS.md](RESULTS.md)

## Reused components (imported where they live, not copied or edited)

* **Loop and System 1**: `rollout_loop.run_rollout` of [experiment 5, round 3](../experiments/5.router-confidence-network/4.training-round-3/rollout_loop.py)
  on the stage 13 code of the [router tests](../experiments/2.system-1-model-router-openjev/tests/README.md), the loop
  of [test 14](../experiments/2.system-1-model-router-openjev/tests/14.test_intervention_network/README.md). `adaptive_wm/loop.py`
  follows it line by line, except that a rejected step goes to the world-model branch instead of the rule policy.
* **Gate**: the round 9 network of [experiment 5](../experiments/5.router-confidence-network/README.md), run
  [`F-gru-h16-dec64-lr3e4-sum` seed 1](../experiments/5.router-confidence-network/10.training-round-9/train_runs/20261114-115854_F-gru-h16-dec64-lr3e4-sum_seed1/config.json)
  (the only round 9 run folder that ships), with the modules `confidence_net`, `history_net`, `labels_v3`, `models_v9`.
* **World model and data**: `jepa.py` and `module.py` of the LeWM clone `model-leworld-model/original-lewm/` (commit
  `8edfeb3`, not tracked), the checkpoint of `quentinll/lewm-cube` in `$STABLEWM_HOME/checkpoints/cube/lewm_object/`
  and the dataset `$STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5` (`STABLEWM_HOME` defaults to
  `datasets/stablewm-data/` at the repository root); setup in the [LeWM README](../model-leworld-model/README.md).

## Reference configuration (design v3, the defaults of `run_adaptive.py`)

| Part | Setting (option) |
|---|---|
| System 1 | test 14 configuration: OpenJev-4B in 4-bit NF4, `shared_prefix` execution, micro-batch 8; the flat nine-option next-action question, then the movement questions; steps of 0.5 and 2 cm (`two_options`); rule margin of test 13 (lift and carry at 12 cm); geometric yaw on approach actions (`--yaw`) |
| Scenes, stops | one cube from the first state of a dataset episode (`--episode`, default 101), or two stacked cubes (`--setup 2`, modes shadow and router_only); stop at 250 steps (400 with two cubes; at least 3 x the expert), after 12 unchanged steps or 3 executed "finished" answers, then the settling check |
| Gate | round 9 `F-gru-h16-dec64-lr3e4-sum` seed 1 (`--gate-run`), checkpoint rule `smooth10` of `eval_v9.py`, epoch 30 (`--gate-checkpoint`); threshold 0.2253 = the score at 90 % validation recall, from `config/gate_calibration.json` (`--threshold`); scope `retry` (`--gate-scope`) |
| Hand-over | 5 executed steps per plan (`--wm-exec-steps`); after 3 plans without a System 1 step in between, the next rejection is overridden and System 1 executes 12 steps (`--max-plans-in-row`, `--cooldown-steps`) |
| CEM | 900 samples, top 90, 30 iterations, scale 1, seed 42, horizon 5 blocks of 5 steps; candidates kept inside the action box [-1, 1]; warm start from the unexecuted blocks (`--wm-*` options, `--no-warm-start`) |
| Goal | the expert frame of the scene's own dataset episode, 25 steps after the expert step matched to the current state (`--wm-goal-offset`) |
| Earlier designs | same code, other options; their chain files ran with the defaults of their time, so to rerun them as they ran, add to each line: design v1 (`smoke.txt`) `--gate-scope grasp --max-plans-in-row 0 --wm-action-box none --wm-samples 300 --wm-topk 30`; design v2 (`smoke_v2.txt`, `threshold_v2.txt`, `batch_v2.txt`) `--wm-samples 300 --wm-topk 30` (the upstream search) |

## The confidence gate

* **Target.** A training row is the first step of a 12-step window inside a grasp-retry chain (two or more attempts on
  one cube): label 1 = immediate error or no progress under router continuation, label 0 = a retry that recovers within
  36 steps. A high score reads "the next 12 steps under System 1 are likely to go wrong", not "this answer is wrong".
* **Inputs and network.** The 71 features of schema v3 (`confidence_net.build_features`: perception of the handled
  cube, finger state, task context, the router's chosen action with its nine probabilities, its movement answers), the
  four causal summaries of `labels_v3` (recomputed step by step by `SummaryTracker`) and the last 16 (observation,
  executed action) items; a GRU (hidden 32), then decision layers 64-32. Another feature list is refused.
* **Threshold.** The score at 90 % validation recall (rule of `eval_v9.py`), reproduced by `calibrate_gate.py` through
  the gate's own scoring path; `config/example_strict_gate.json` uses 0.6595 (validation precision 0.9).
* **Scope** (`--gate-scope`). Trained on grasp-retry windows only, the network saturates near 1 on approach and release
  states, so rejections apply only inside a scope: `retry` (default) from an observed failed attempt on the handled cube
  (hold lost, or fingers `closed_empty`, `opening` or `open` after a close) until the cube is held at the carry height;
  `grasp` from any grasp attempt until then (first attempts that go well included); `all` at every step (test 14).

## The world-model branch

* **Model and inputs** (`world_model.py`): the clone's `JEPA`, `ARPredictor`, `Embedder` and `MLP` with a ViT-tiny
  `transformers.ViTModel` encoder (the checkpoint's `transformers` 4.57 tensor names renamed one to one, strict load);
  224 x 224 `front_pixels` frames (pixel mode of test 9), ImageNet normalization; actions z-scored with
  `config/lewm_action_stats.json`, 5 steps per 25-value block.
* **Goal** (`goals.py`): the expert frame 25 steps after the expert step of the scene's own dataset episode that is in
  the same task stage and nearest to the current gripper and cube positions. There is no such goal for two cubes (and
  the checkpoint is single-cube), so `run_adaptive.py` refuses `--setup 2` in adaptive mode.
* **Plan** (`planner.py`, `cem.py`): one CEM solve of 5 blocks (25 steps); its first 5 actions, clipped to [-1, 1], run
  without asking the router; the action box clamps every candidate into [-1, 1] before scoring. `cem.py` ports
  `stable_worldmodel` 0.1.1 line by line, since the package pins `transformers` 4.57 and OpenJev-4B needs 5.12.

## Running

Requirements: the simulator venv of the OpenJev tests ([test 9 README](../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/README.md)) with OpenJev-4B in the Hugging Face cache
([experiment 2 README](../experiments/2.system-1-model-router-openjev/README.md)); the LeWM clone, checkpoint and dataset (above); the git-ignored expert records of the
scene episodes (section Setup of the [experiment 5 README](../experiments/5.router-confidence-network/README.md)); a CUDA GPU with about 8 GB, one run at a time.

```bash
# Command Breakdown:
# cd model-adaptive-world-model   -> this folder, from the repository root; every later command runs here
# export HF_HOME=... HUGGINGFACE_HUB_CACHE=... MUJOCO_GL=egl -> the Hugging Face cache (and its hub folder) that holds
#                                    OpenJev-4B; headless MuJoCo rendering through EGL (no display needed)
# PY=...                          -> shell variable: the Python of the test 9 simulator venv
# $PY run_adaptive.py             -> one closed-loop episode of the adaptive reasoning system, saved under runs/
#   --episode 101 --mode adaptive -> the one-cube scene of dataset episode 101; the gate decides the branch (both are
#                                    defaults; --mode shadow: the gate is only logged; router_only: System 1 alone)
#   --tag demo                    -> suffix of the run folder: runs/<stamp>_episode-101_adaptive_demo/
#   --config config/example_strict_gate.json --episode 102 -> argument defaults from a JSON file (keys = argument names
#                                    with underscores); the command line still wins (here the episode)
#   --help                        -> every option, e.g. --plan offcentre_close --severity severe --seed 0 (a disturbance)
cd model-adaptive-world-model
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
PY=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
$PY run_adaptive.py --episode 101 --mode adaptive --tag demo
$PY run_adaptive.py --config config/example_strict_gate.json --episode 102
```

Chains, summaries, the two tracked config files and the tests (see "Tests" below):

```bash
# Command Breakdown:
# bash run_chain.sh chains/batch_v3.txt batch_v3 -> one run_adaptive.py call per line of the chain file, in sequence
#                                    (venv, cache, MUJOCO_GL set inside); batch_v3 names logs/chain_batch_v3.log and .out
# python3 summarize_runs.py runs/batch_v3 -> markdown table of the runs in that folder (no folder: all, to runs/summary.md)
# python3 compare_pairs.py runs/batch_v3 -> shadow (System 1 alone) against adaptive, paired by scene and seed, into
#                                    runs/batch_v3/pairs.md (--shadow-from <folder>: the shadow runs of another folder)
# <experiment 5 venv> calibrate_gate.py -> score at 90 % validation recall of every F-gru-h16-dec64-lr3e4-sum run found
#                                    (seed 1 ships; train_v9.py retrains the others; scikit-learn) -> config/gate_calibration.json
# $PY prepare_action_stats.py     -> the LeWM action normalizer from the dataset: config/lewm_action_stats.json
# $PY tests/test_gate.py          -> gate test (--max-runs N: only the first N round 9 runs; the default 0 = all)
# $PY tests/test_world_model.py --action-box -> world-model test, box-constrained CEM as in the loop (--no-exec-clip:
#                                    unclipped execution as upstream; --skip-checks: planning part only)
# $PY tests/test_branches.py      -> branch test on episode 101 (--episode changes the scene)
# $PY tests/planner_hard_starts.py --action-box -> planner diagnostic, box-constrained CEM (--samples 900 --topk 90:
#                                    the design v3 search instead of the upstream 300 and 30)
# python3 tests/compare_reference.py RUN.json TEST14_RUN.json -> a shadow run's rollout file (runs/<id>/<id>.json)
#                                    against the test 14 rollout of the same scene
bash run_chain.sh chains/batch_v3.txt batch_v3
python3 summarize_runs.py runs/batch_v3
python3 compare_pairs.py runs/batch_v3
../experiments/5.router-confidence-network/.venv/bin/python calibrate_gate.py
$PY prepare_action_stats.py
$PY tests/test_gate.py
$PY tests/test_world_model.py --action-box
$PY tests/test_branches.py
$PY tests/planner_hard_starts.py --action-box
python3 tests/compare_reference.py RUN.json TEST14_RUN.json
```

**Memory (optional, Linux with systemd).** A detached chain under a memory cap (the kernel reclaims file-backed weight pages):

```bash
# Command Breakdown:
# setsid nohup ... &              -> new session that survives closing the terminal, running in the background
# systemd-run --user --scope --slice=policy.slice -> a transient scope in a shared user slice (created when missing)
#   -p MemoryMax=6G -p MemorySwapMax=0 -> at most 6 GB of memory and no swap: on overflow only this job is stopped
# bash run_chain.sh ... > /dev/null 2>&1 -> the plain chain command; terminal output discarded (the chain keeps logs)
setsid nohup systemd-run --user --scope --slice=policy.slice -p MemoryMax=6G -p MemorySwapMax=0 bash run_chain.sh chains/batch_v3.txt batch_v3 > /dev/null 2>&1 &
```

## Tests

| Test | What it checks | Needs |
|---|---|---|
| [test_gate.py](tests/test_gate.py) | the on-line gate path (summaries, features, history window, score) reproduces the round 9 training rows; the decision rule and the scopes | CPU; the round 9 rollouts `10.training-round-9/runs/night*`, not tracked: regenerate them with `generate_v9.py` ([round 9 README](../experiments/5.router-confidence-network/10.training-round-9/README.md)) |
| [test_world_model.py](tests/test_world_model.py) | strict load, embedding statistics, prediction against a copy baseline and shuffled actions, the upstream LeWM planning protocol on its 10 dataset starts | GPU; the LeWM checkpoint and the dataset |
| [test_branches.py](tests/test_branches.py) | System 1 branch, world-model branch, shadow equal to router_only, bounded hand-over, action box; on-line summaries equal `labels_v3.label_rollout`; complete `decisions.jsonl` | GPU; a scripted router instead of OpenJev, the real gate and LeWM, the dataset and the expert records of episode 101 |
| [planner_hard_starts.py](tests/planner_hard_starts.py) | diagnostic: the planner alone on 30 dataset starts where the cube moves at least 4 cm | GPU; the LeWM checkpoint and the dataset |
| [compare_reference.py](tests/compare_reference.py) | regression: a shadow run of this folder against the test 14 run of the same scene, state by state | standard library; a test 14 run, git-ignored and recreated with the [test 14 scripts](../experiments/2.system-1-model-router-openjev/tests/14.test_intervention_network/README.md) |

## Files

| File | Role |
|---|---|
| [run_adaptive.py](run_adaptive.py), [run_chain.sh](run_chain.sh) | entry point: one episode with every option above; the lines of a chain file as runs, one after the other, with logs |
| [adaptive_wm/paths.py](adaptive_wm/paths.py), [gate.py](adaptive_wm/gate.py) | locations of the reused components and `sys.path` set-up; `ConfidenceGate` (a round 9 run, scored on-line) and `SummaryTracker` (causal summaries, scopes) |
| [adaptive_wm/world_model.py](adaptive_wm/world_model.py), [cem.py](adaptive_wm/cem.py), [goals.py](adaptive_wm/goals.py), [planner.py](adaptive_wm/planner.py) | `LeWorldModel` (clone blocks, ViT encoder, key renaming), `ActionNormalizer`; `CEMSolver` (the port, optional action box); `ExpertGoals`; `WorldModelBranch` (plan, executed block, warm start, records) |
| [adaptive_wm/loop.py](adaptive_wm/loop.py) | `run_episode` (the test 14 loop with the gate and the two branches; for the [model comparison](../model-comparison/README.md) also a prebuilt `scene`, a `goals` source and `mode="policy"` with an `actor`), `ScriptedRouter` (tests only) |
| [calibrate_gate.py](calibrate_gate.py), [prepare_action_stats.py](prepare_action_stats.py), [summarize_runs.py](summarize_runs.py), [compare_pairs.py](compare_pairs.py) | write [config/gate_calibration.json](config/gate_calibration.json) (five seeds, repository-relative checkpoint paths) and [config/lewm_action_stats.json](config/lewm_action_stats.json) ([config/example_strict_gate.json](config/example_strict_gate.json) is a `--config` example); one table of runs; shadow against adaptive runs, paired by scene and seed |
| [chains/reference.txt](chains/reference.txt), [smoke.txt](chains/smoke.txt), [smoke_v2.txt](chains/smoke_v2.txt), [threshold_v2.txt](chains/threshold_v2.txt), [batch_v2.txt](chains/batch_v2.txt), [batch_v2_cem900.txt](chains/batch_v2_cem900.txt), [batch_v3.txt](chains/batch_v3.txt) | run lists: shadow regression against test 14; design v1; design v2 (smoke, threshold, batch); the v2 hand-over scenes with the v3 search; design v3 batch |

**Outputs** (git-ignored, recreated by the commands above): `runs/<stamp>_<scene>_<mode>[_<tag>]/` (or under
`--out-dir`) with `config.json` (resolved arguments, gate, world-model settings), `decisions.jsonl` (one line per
executed step: router choice, gate score and decision, branch, plan, action), `<id>.log`, `<id>.json` (the rollout in
the `run_rollout` format) and `summary.json`; `runs/summary.md`, `<folder>/pairs.md`, `logs/` and `tests/results/`.
