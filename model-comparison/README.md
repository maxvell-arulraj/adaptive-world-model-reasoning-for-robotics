# Model comparison: five controllers on the same 84 scenes

Five controllers of a simulated robot arm drive the same pick-and-place scenes of the OGBench cube task (one cube to
its target, or two cubes stacked). All of them run inside one shared closed loop, so only the part that chooses the
next action differs. Three follow-up studies reuse the saved runs: a short-task replay evaluation, the adaptive reasoning
system with the upstream CEM search, and a continuous-policy probe.

Results: [RESULTS.md](RESULTS.md)

## Models

| Name (`--models`) | What drives the robot | Folder |
|---|---|---|
| `router` | System 1 alone: the OpenJev-4B LLM router picks every step; the confidence gate only scores (shadow mode) | [model-adaptive-world-model](../model-adaptive-world-model/README.md) |
| `adaptive` | Adaptive reasoning system (design v3): router + confidence gate; after a failed grasp, a rejected proposal hands the next 5 steps to LeWM + CEM (900 samples / top 90; at most 3 plans in a row, then 12 router steps) | [model-adaptive-world-model](../model-adaptive-world-model/README.md) |
| `continuous` | Continuous policy network (MLP `A_mlp-rel-bce`, seed 0): one 5-value command per step | [model-continuous-policy-network](../model-continuous-policy-network/README.md) |
| `lewm` | LeWM + CEM alone (upstream search: 300 samples, 30 iterations, top 30): a new plan every 5 steps toward a goal image | [model-leworld-model](../model-leworld-model/README.md) |
| `fast_lewm` | Fast LeWM + CEM alone (its own evaluation settings and venv, via `fast_lewm_server.py`): a new plan every 5 steps toward a goal image | [model-fast-leworld-model](../model-fast-leworld-model/README.md) |

Identical for every model (`run_compare.py`):

* **Loop**: `adaptive_wm.loop.run_episode` of `model-adaptive-world-model`; the other controllers are in `actors.py`.
* **Light scene** (`light.py`): first state of a dataset episode on the pixel-mode simulator of the router loop, so
  rendered frames have the colours of the dataset frames LeWM was trained on.
* **Disturbance**: the same injection, started only when its trigger state comes up (so it can miss a model).
* **Stop rules**: `finished`, a step cap (250 steps with one cube, 400 with two) or a stall; then the settling check.
* **Goal frames**: the expert frames of `goals/` for every world-model planner; CEM generator reset at every scene.
* **One job at a time** (`run_all.sh`): no two models share the GPU or the CPU.

## Scenes and goal frames

`make_scenes.py` (standard library only) writes `scenes_v1.json` from the continuous policy's evaluation suites
(`model-continuous-policy-network/manifest/eval_suites_v1.json`); every model runs the scenes in the same order:

* **60 one-cube scenes** of `test_clean` (held out from the continuous policy's training), spread over 216 episodes:
  45 clean, 15 with one disturbance (`early_close`, `offcentre_close`, `repeated_close`, 5 each).
* **24 two-cube scenes** of `heldout_two_cube` (cube 1 on the target, cube 2 on top; never trained on by any model),
  spread over 121 pairs.

**Goal frames** (`make_goals.py`): as in the LeWM evaluation protocol, the goal image is the expert frame 25 steps
ahead. The OGBench cube oracle drives every scene once: frames in `goals/<scene id>.npz`, steps and stable success in
`goals/expert_reference.json` (the reference row); `light.RolloutGoals` picks the frame for a visited state. Every
lane reads `goals/` (git-ignored), so it is built first.

## Measures (`analyse.py`)

* **Stable success**: the rules say `finished` and the settling check holds (cube on its target; two cubes: stacked).
* **Step time**: decision + simulator step of the model-driven steps; **decision time**: the model part only;
  **episode time**: scene set-up to the end of the settling check (mean, p50, p95).
* **Who decided** (`adaptive`): share of steps and decisions taken by the router and by the computed path.
* **Error labels**: one per failed run (defined in `analyse.py`), with mechanism measures (grasp distance, close
  commands far from the cube, gate scores, the effect of one world-model plan).
* **Left out**: scenes where every model stops at step 0 (cube already on its target).

## Follow-up studies

**Short-task replay evaluation** (`replay_*.py`). Runs LeWM and fast LeWM on short tasks with their original protocol
(goal 25 steps ahead, 50-step budget, one 25-step plan executed in full, CEM 300 samples, 30 iterations, top 30, seed
42) and compares their computation with the adaptive reasoning system's. A task is a 25-step segment of an adaptive reasoning system
run without an injected disturbance, restored exactly, with the frame 25 executed steps later as its goal. Goal check
(`replay_lib.goal_check`, same for all): every cube and the gripper within 4 cm, gripper opening within 0.2, yaw
ignored. The adaptive reasoning system reaches its own goals by construction, so world-model goal attainment is a diagnostic,
not a success rate. **Depends on** `runs/adaptive/` of the main comparison (rerun it first).

**Adaptive reasoning system with the upstream CEM search** (`cem300_*`). Design v3 plans with CEM 900 samples / top 90, the
world models with the upstream 300 / top 30; this study reruns the adaptive reasoning system with 300 / top 30 on the scenes
where design v3 handed over (listed in `cem300_run_all.sh`; check the list after a rerun) and links the other runs, as
nothing before the first hand-over depends on the planner. All models are compared at shorter step caps (160 with one
cube, 250 with two, applied afterwards to the main runs); the two-cube replay is rebuilt in `cem300/replay/`, where
unchanged tasks keep their results. **Depends on** the main comparison (`runs/`, `results/runs.csv`) and `replay/`.

**Continuous-policy probe** (`continuous_replay_eval.py`, `continuous_probe_analyse.py`). The unchanged continuous
policy on the replay tasks (one cube: `replay/`; two cubes: `cem300/replay/`), same budget and goal check. It does not
see the replay goal, so attainment shows whether its normal path passes through the recorded goal. A pilot adds full
episodes on 6 evenly spaced two-cube scenes (250-step cap). **Depends on** the replay evaluation and the CEM 300 study.

## How to rerun

The first command enters this folder from the repository root. Venvs are git-ignored and built in their own folders:
`V` is the shared test 9 venv ([setup](../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/README.md)),
fast LeWM runs in `../model-fast-leworld-model/.venv` (Python 3.10, started by `actors.py`), figures use the
matplotlib venv of [experiment 5](../experiments/5.router-confidence-network/README.md). Router lanes read OpenJev-4B
from the Hugging Face cache that `run_all.sh` and `cem300_run_all.sh` set (`HF_HOME`, `HUGGINGFACE_HUB_CACHE` under
`$HOME/.cache/huggingface`; edit if needed, set by hand for `run_compare.py` alone). Optional: the header comment of
each `*.sh` chain shows a detached run under a systemd memory cap (create its log folder first).

**Main comparison** (`run_compare.py` alone runs one lane or a subset: `--models`, `--only`, `--kind`, `--out`):

```bash
# Command Breakdown:
# cd model-comparison            -> enter this folder (the scripts use paths relative to it)
# V=...                          -> shell variable holding the path of the test 9 venv's Python ($V runs it)
# python3 make_scenes.py         -> optional, system Python: writes the tracked scenes_v1.json again from the suites
# MUJOCO_GL=egl $V make_goals.py -> MUJOCO_GL=egl: headless rendering through EGL (no display); expert rollouts -> goals/
# bash run_all.sh                -> run the chain script: lanes continuous, router + adaptive, fast_lewm, lewm in a row
#                                   -> runs/, logs/; finished runs are skipped, a failed lane gets up to 3 tries
# $V analyse.py                  -> tables: results/summary.md, results/errors.md, results/runs.csv
# ../experiments/5.router-confidence-network/.venv/bin/python figures.py -> experiment 5 venv: results/figures/*.png
cd model-comparison
V=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
python3 make_scenes.py
MUJOCO_GL=egl $V make_goals.py
bash run_all.sh
$V analyse.py
../experiments/5.router-confidence-network/.venv/bin/python figures.py
```

**Follow-up studies**, in this order (each reads the outputs of the ones before it; `V` as above):

```bash
# Command Breakdown:
# Replay evaluation
# MUJOCO_GL=egl $V replay_tasks.py --kind single|two -> headless rendering; tasks of one kind (single = one cube,
#     two = two cubes) from runs/adaptive/ -> replay/tasks/, replay/tasks.json (index), replay/validation/
# bash replay_run_all.sh single|two -> chain script for one kind: lanes check (restore validation, no model), lewm,
#     fast_lewm in a row with CEM seed 42 -> replay/runs/<lane>/; finished tasks are skipped, up to 3 tries per lane
# for s in 43 44; do for k in single two; do ...; done; done -> optional: both kinds ($k) again with CEM seeds 43
#     and 44 ($s, the second argument) -> replay/runs_seed<seed>/, no check lane
# $V replay_analyse.py, then replay_figures.py (experiment 5 venv) -> tables and figures in replay/results/
# CEM 300 study
# bash cem300_run_all.sh -> links the runs without a hand-over into cem300/runs/adaptive/; reruns the hand-over scenes
#     (run_compare.py --wm-samples 300 --wm-topk 30: CEM 300 samples, top 30; --cap-single 160 --cap-two 250: step
#     caps); builds the two-cube replay in cem300/replay/, reuses unchanged results (cem300_reuse.py), runs the
#     check, lewm and fast_lewm lanes; tables in cem300/replay/results/ and cem300/results/, logs in cem300/logs/
# cem300_figures.py (experiment 5 venv) -> cem300/results/figures/*.png
# Continuous-policy probe
# MUJOCO_GL=egl $V continuous_replay_eval.py --kind single --out continuous_probe/replay_single -> the policy on
#     every one-cube task (--kind single) of replay/, 50 steps each; one JSON per task in the --out folder
# REPLAY_DIR=cem300/replay ... --kind two --out continuous_probe/replay_two -> REPLAY_DIR (environment variable read
#     by replay_lib.py): the same on the two-cube tasks of cem300/replay/ instead of replay/
# python3 -c '...' -> run the quoted code: copies two-cube scenes 0, 5, 9, 14, 18, 23 of scenes_v1.json (the pilot)
#     to continuous_probe/pilot_scenes.json
# $V run_compare.py --models continuous --scenes continuous_probe/pilot_scenes.json --cap-two 250 --out ...
#     -> full episodes of the continuous policy on the pilot scenes, two-cube step cap 250 -> continuous_probe/episodes/
# $V continuous_probe_analyse.py -> continuous_probe/summary.md, summary.json, replay_results.csv
# README animation
# MUJOCO_GL=egl $V replay_gif.py -> replays the recorded actions of the four controllers on replay task s1286@025
#     (--task to pick another one-cube task) from the same start state, renders every step and writes the tracked
#     figures/replay_comparison.gif (51 frames, about 10 s); needs replay/, continuous_probe/ and runs/adaptive/
MUJOCO_GL=egl $V replay_tasks.py --kind single
MUJOCO_GL=egl $V replay_tasks.py --kind two
bash replay_run_all.sh single
bash replay_run_all.sh two
for s in 43 44; do for k in single two; do bash replay_run_all.sh $k $s; done; done
$V replay_analyse.py
../experiments/5.router-confidence-network/.venv/bin/python replay_figures.py
bash cem300_run_all.sh
../experiments/5.router-confidence-network/.venv/bin/python cem300_figures.py
MUJOCO_GL=egl $V continuous_replay_eval.py --kind single --out continuous_probe/replay_single
REPLAY_DIR=cem300/replay MUJOCO_GL=egl $V continuous_replay_eval.py --kind two --out continuous_probe/replay_two
python3 -c 'import json; t = [s for s in json.load(open("scenes_v1.json"))["scenes"] if s["kind"] == "two"]; json.dump({"indices": [0, 5, 9, 14, 18, 23], "scenes": [t[k] for k in (0, 5, 9, 14, 18, 23)]}, open("continuous_probe/pilot_scenes.json", "w"), indent=2)'
$V run_compare.py --models continuous --scenes continuous_probe/pilot_scenes.json --cap-two 250 --out continuous_probe/episodes
$V continuous_probe_analyse.py
MUJOCO_GL=egl $V replay_gif.py
```

## Files

| File | Role |
|---|---|
| `make_scenes.py`, `scenes_v1.json` | scene list |
| `make_goals.py`, `light.py` | expert goal frames; light scenes and `RolloutGoals` |
| `actors.py`, `fast_lewm_server.py` | continuous policy, LeWM + CEM and fast LeWM + CEM as controllers; fast LeWM planner process |
| `run_compare.py`, `run_all.sh` | runner (models loaded once per lane, finished runs skipped) and the four-lane chain |
| `analyse.py`, `figures.py` | tables and figures of the main comparison |
| `replay_lib.py`, `replay_tasks.py` | replay goal check, exact restore, state and frame checks, fixed goal; task builder |
| `replay_eval.py`, `replay_run_all.sh` | replay runner (lanes `check`, `lewm`, `fast_lewm`) and its chain |
| `replay_analyse.py`, `replay_figures.py` | replay tables and figures |
| `cem300_run_all.sh`, `cem300_reuse.py`, `cem300_analyse.py`, `cem300_figures.py` | CEM 300 chain; reuse of the results of unchanged replay tasks; tables (also rewritten alone from existing runs); figures |
| `continuous_replay_eval.py`, `continuous_probe_analyse.py` | continuous policy on the replay tasks; probe tables |
| `replay_gif.py`, `figures/replay_comparison.gif` | the root README animation: four controllers side by side on one replay task (recorded actions replayed and rendered, each path checked against its log) |

## Outputs

Every output folder is git-ignored and recreated by the commands above: `goals/`, `runs/` (per model and scene:
`summary.json`, `decisions.jsonl`, log, full rollout JSON), `logs/`, `results/`, `replay/`, `cem300/`, `continuous_probe/`.
The README animation `figures/replay_comparison.gif` (1.7 MB) is tracked.
