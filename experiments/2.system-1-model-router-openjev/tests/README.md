# OpenJev-4B router: tests

Fourteen numbered tests take the 4-bit OpenJev-4B router from loading the model to a closed loop in the OGBench
simulator, each one building on the previous one. The setup (download, Hugging Face cache, 4-bit patch, OpenJev
install, `ask_openjev.py`, venvs) is in the [experiment README](../README.md), the results in
[RESULTS.md](../RESULTS.md). Each test folder has a README.md with its question, commands, options and outputs.

## Conventions

- **Tests 1 to 8** run from the experiment folder with the experiment venv: `.venv/bin/python tests/<folder>/<script>.py`.
  The scripts find `openjev_4bit.py`, `ask_openjev.py` and the `original-openjev/` clone on their own, print a summary
  and write a timestamped log (`<script>_<timestamp>.log`) into their folder; test 8 also writes the records
  `episode-<id>_steps.json` and `test_episode_replay_<timestamp>.json`.
- **Tests 9 to 14** run from their own folder with the shared venv of test 9 (`9.test_closed_loop/.venv`) and
  `MUJOCO_GL=egl` (headless rendering). Each closed-loop run writes one folder under `<setup>/runs/` with the run JSON
  (one entry per visited state), its log and, for most scripts, PNG frames (`--no-images` skips them). The
  `run_stage*.sh` chains of tests 10, 11, 12 and 14 run the scenes of a test one after the other (one router at a time
  on the GPU) and write `*.log` and `*.out` next to themselves; `compare_runs.py` (standard library only) tabulates
  every run of its test.
- **Git-ignored outputs.** Logs, `*.out`, PNG frames, `runs/` folders, the test 8 result JSON, the simulator check
  outputs of test 9 and the stage 8 records are covered by the `.gitignore` of the experiment folder: a fresh clone
  holds none of them, and the scripts recreate them.
- **Hugging Face cache.** Every router run needs `HF_HOME` / `HUGGINGFACE_HUB_CACHE` pointing at the cache that holds
  OpenJev-4B (see the experiment README). `compare_runs.py`, `flip_check.py` and the simulator check of test 9 load
  no model.
- **Inputs that are not tracked.** The dataset `cube_single_expert.h5`, read from `$STABLEWM_HOME/datasets/ogbench/`
  (default `datasets/stablewm-data/` under the repository root). The stage 8 records `episode-<id>_steps.json` that
  tests 8 to 14 start from: episode 42 in `8.test_episode_replay/`, episodes 43 to 70 in its `holdout/`; tests 10 to 14
  read episodes 99 to 104 from experiment 5. For tests 10 and 14, a network trained in
  [experiment 5](../../5.router-confidence-network/README.md), passed as `--run <training run folder>`.

The stage 8 records are rebuilt from the dataset (only the timestamp and the source path inside them differ), from
the experiment folder:

```bash
# Command Breakdown:
# OUT=$(mktemp -d)      -> create a new empty temporary folder and keep its path in OUT
# MUJOCO_GL=egl         -> headless MuJoCo rendering through EGL, as the scripts expect
# tests/9.test_closed_loop/.venv/bin/python ../5.router-confidence-network/4.training-round-3/prepare_episodes.py
#                       -> per episode, run the perception converter (episode_to_perception.py of experiments/4.test-scripts),
#                          then extract_episode.py of test 8 on its output
#   --episodes 42-70    -> episode 42 and the holdout episodes 43 to 70 (add --dataset <file> when the dataset is not
#                          under datasets/stablewm-data/ of the repository)
#   --out-dir "$OUT"    -> write $OUT/perception/ and $OUT/records/episode-<id>_steps.json
# cp ... tests/8.test_episode_replay/ -> copy the record of episode 42 where the tests read it
# mkdir -p ...holdout   -> create holdout/ when it is missing (-p: no error if it exists)
# cp ...{43..70}...     -> copy the records of episodes 43 to 70 into holdout/ (the shell expands {43..70} to every number)
OUT=$(mktemp -d)
MUJOCO_GL=egl tests/9.test_closed_loop/.venv/bin/python ../5.router-confidence-network/4.training-round-3/prepare_episodes.py --episodes 42-70 --out-dir "$OUT"
cp "$OUT"/records/episode-42_steps.json tests/8.test_episode_replay/
mkdir -p tests/8.test_episode_replay/holdout
cp "$OUT"/records/episode-{43..70}_steps.json tests/8.test_episode_replay/holdout/
```

One test of each group, from the experiment folder:

```bash
# Command Breakdown:
# .venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py
#                               -> test 3 with the experiment venv; writes test_simple_use_case_<timestamp>.log in its folder
# cd tests/11.test_step_options -> tests 9 to 14 run from their own folder
# MUJOCO_GL=egl                 -> headless MuJoCo rendering through EGL
# ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_steps.py -> one run of setup 1, shared venv
#   --policy openjev            -> the router drives the arm (rules: the rule policy, no model)
#   --episode 42                -> start from the stored first state of episode 42
#   --ladder new                -> the step options of test 11 (stage9: those of test 9)
.venv/bin/python tests/3.test_simple_use_case/test_simple_use_case.py
cd tests/11.test_step_options
MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_steps.py --policy openjev --episode 42 --ladder new
```

## Index

| Test | Question | Setup | Main scripts |
|---|---|---|---|
| [1.test_load_4bit](1.test_load_4bit/README.md) | Does the Qwen3.5 backbone fit on the 8 GB GPU in 4-bit NF4 and run a forward pass? | Transformers + BitsAndBytes only, no OpenJev runtime; one sentence | `test_load_4bit.py` |
| [2.test_engine_4bit](2.test_engine_4bit/README.md) | Does the unmodified `DecisionEngine` run through `patch_openjev()` and answer the upstream example? | full OpenJev stack with `fla-core`; upstream `examples/decision.json` | `test_engine_4bit.py` |
| [3.test_simple_use_case](3.test_simple_use_case/README.md) | Can the model judge simple robot states: non-spatial questions, 1-D distances (the Laya grid), a 1-D rail, 3-D pick-and-place states? | four sections of generated questions with a computed ground truth; early stop under `--min-accuracy` | `test_simple_use_case.py` |
| [4.test_3d_distance](4.test_3d_distance/README.md) | Which single 5 cm move brings the gripper closest to the cube, under which state, question and label wording? Then diagonals, a chain of axis, sign and step questions, obstacles | generated cases, stages 1 to 9 (`--stages`) | `test_3d_distance.py` |
| [5.test_pick_place](5.test_pick_place/README.md) | Which pick-and-place phase comes next, from a `Goal:` and a `Current situation:` section with trap situations? Then the movement chain toward the named object | `--mode explore` over wordings, `--mode chain` with one wording | `test_pick_place.py` |
| [6.test_pick_place_diag](6.test_pick_place_diag/README.md) | Same with axis pairs and tracked margins: which design hands unclear situations (unknown, not visible, conflicting sensors) to the world-model planner? | `--escalation option`, `gate` or `threshold` | `test_pick_place_diag.py` |
| [7.test_pick_place_path](7.test_pick_place_path/README.md) | When the move is unclear (under 2 cm between the offsets that decide the axis pair), should the model or the code call the path computer? Then shared-prefix execution and a fixed movement request | `--strategy option`, `threshold` or `code`; `--execution-mode`, `--movement` | `test_pick_place_path.py` |
| [8.test_episode_replay](8.test_episode_replay/README.md) | How does the router answer on cycle 1 of real dataset episodes: flat nine options or two levels, which wording, what score on unseen episodes? | records of episodes 42 to 70, extracted from their perception JSON | `extract_episode.py`, `test_episode_replay.py`, `test_wording_flat.py` |
| [9.test_closed_loop](9.test_closed_loop/README.md) | Can the router drive the OGBench simulator from the stored first state of an episode until the task is done? | setup 1: one cube, compared with the expert; setup 2: two cubes from two episodes stacked on one target; rule policy and router | `check_simulator.py`, `closed_loop.py`, `stack_two_cubes.py`, `replay_run.py` |
| [10.test_confidence_network](10.test_confidence_network/README.md) | What does the confidence network of experiment 5 do when it judges every router answer in that loop: a flag that hands the step to the rule policy (stand-in for the computed path), and a yaw command? | one cube on episode 99, two cubes on 99 + 100; a training run of experiment 5 | `net_policy.py`, `closed_loop_net.py`, `stack_two_cubes_net.py`, `run_stage10.sh` |
| [11.test_step_options](11.test_step_options/README.md) | Do step options of 0.5, 1 and 2 cm work in the loop, instead of 1 to 20 cm, whose largest three saturate the same action? | 11 scenes (episodes 42, 51 to 54, 99; five two-cube scenes), both option sets, rule policy and router | `step_options.py`, `closed_loop_steps.py`, `stack_two_cubes_steps.py`, `run_stage11.sh` |
| [12.test_step_wording](12.test_step_wording/README.md) | Do rewritten step and axes questions fix the router's use of those options? | the scenes of test 11; variants `none`, `step`, `axes`, `both`, `distance`, `two_options` | `question_wording.py`, `closed_loop_wording.py`, `stack_two_cubes_wording.py`, `run_stage12.sh` |
| [13.test_rule_margin](13.test_rule_margin/README.md) | Does a margin at the edge of "high" (the lift aims at 12 cm, the carry holds 12 cm) stop the rule labels from flipping between "lift the cube" and "move above the target"? | the loop of test 12 `two_options`; the result is the "stage 13" loop that experiment 5 imports | `rule_margin.py`, `closed_loop_margin.py`, `stack_two_cubes_margin.py`, `flip_check.py` |
| [14.test_intervention_network](14.test_intervention_network/README.md) | What do the round 3 (current state) and round 4 (GRU memory) networks of experiment 5 do in the stage 13 loop, in shadow mode and applied through the rule stand-in? | one cube on episodes 99, 101, 102; two cubes on 99 + 100 and 103 + 104; a round 3 or round 4 training run | `closed_loop_r34.py`, `run_stage14.sh` |
