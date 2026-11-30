# Continuous policy network (baseline)

An end-to-end baseline for the OGBench cube task: a network maps the current state of the task to one OGBench command
per step (`[dx, dy, dz, dyaw, gripper]` in [-1, 1]). It learns by behaviour cloning from an expert's labels and runs in
the same simulator, on the same scenes and with the same completion check as the adaptive world model system
([model-adaptive-world-model](../model-adaptive-world-model/README.md)).

The model comparison ([model-comparison](../model-comparison/README.md)) loads the run
[`train_runs/A_mlp-rel-bce_seed0/`](train_runs/A_mlp-rel-bce_seed0/config.json) (its `config.json` and `model_best.pt`:
an MLP with relative inputs and a cross-entropy gripper head, seed 0) as its `continuous` controller.

Results: [RESULTS.md](RESULTS.md)

## Design choices

* **Expert**: the OGBench closed-loop cube oracle (`CubeMarkovOracle`) as a pure function of the state
  (`common.expert_action`; its random end pose is fixed 25 cm above the target, so one state gets one action). Unlike
  the timed plan oracle behind `cube_single_expert.h5`, it labels any state, including states stored by round 9 runs,
  whose own actions (rules, scripts, router) are never used as labels.
* **Inputs**: the 15 numbers behind the router's situation text (`common.RAW_FIELDS`): gripper position, yaw, opening,
  opening velocity, contact; position and yaw of the cube to handle and of its target (simulator pose, privileged as
  for the router). `policy_lib.features` gives `raw` (standardised) or `rel` (20 numbers: gripper, cube and target
  differences, yaw errors with the cube's 4-fold symmetry, heights, gripper state). With two cubes the code picks the
  cube to handle and its target, so the policy always sees one cube.
* **Outputs and losses**: a chunk of K actions (K = 1: one per step), each with four moves (`dx, dy, dz, dyaw`, squared
  error) and a gripper logit (binary cross-entropy, or squared error as an ablation). The policy commands yaw, which
  the router leaves out on purpose.
* **Networks** (`policy_lib.py`): `mlp` (current state), `gru` (last H states), `transformer` (last H states as tokens,
  K learned queries decoded against them: the ACT chunk decoder without its CVAE). A chunk is replanned every step
  (`first`), averaged over overlapping predictions (`ens:<m>`, as in ACT) or played for n steps (`open:<n>`).
* **Split by scene** (a scene is the stored first state of a dataset episode): episodes 0 to 97 keep their round 9
  split ([`split_v9.json`](../experiments/5.router-confidence-network/10.training-round-9/splits/split_v9.json)), 98 to
  130 are left out, new episodes from 200 on go 80 / 10 / 10 to train, validation and test, and the next ones to the
  held-out sets. Two-cube scenes are never trained on.

## Sets and evaluation suites

| Set (`sets/<set>.npz`) | Content | Purpose |
|---|---|---|
| `train`, `val`, `test` | single-cube scenes: one clean expert rollout per scene, noisy expert rollouts (two per training scene, one elsewhere), the relabelled round 9 runs of the split | fitting, selection, offline test error |
| `heldout_two_cube` | pairs of new episodes, two cubes stacked on one target, a clean and a noisy expert rollout each (pairs starting closer than 8 cm are dropped) | held-out set 1, never trained on |
| `heldout_failures` | new scenes, each run with two of the four severe round 9 setups; rules and scripts drive up to the hand-over, then the expert | held-out set 2, hard starts |

A noisy rollout disturbs the executed action (Gaussian noise 0.2 on moves and yaw, bursts of 2 to 6 steps with a 3 %
chance per step, the gripper flipped in a fifth of the bursts); its label stays the clean expert action. A set row holds
`raw` (15), `other_cube` (3), `expert` (5, the label), `executed` (5), `source`, `origin` (0 clean, 1 noisy, 2 expert
after a setup, 3 round 9, 4 DAgger), `after_handover`, `cube`, `run` (index in `sets/<set>_runs.json`) and `step`.

Closed-loop suites (`manifest/eval_suites_v1.json`): `val_clean` / `test_clean` (stored first state), `val_setups` /
`test_setups` (after a severe round 9 setup), `val_noisy` / `test_noisy` (training noise on the policy's own commands),
`heldout_two_cube` (each pair from its first state), `heldout_failures` (as in the set), `train_*` for DAgger only.

## Ablation study and metrics

* **Closed loop**: the network drives the simulator from the actor seat of `common.run_episode`
  (`policy_lib.PolicyActor`). One stop monitor stops every policy and the expert (`common.placed_and_released`: cube
  within 4 cm of its target, cube 2 stacked in two-cube scenes, fingers open); the round 3 settling check then gives
  the **stable success**. Step cap: 250 actor steps (500 with two cubes); a setup that never hands over is not counted.
* **Selection**: mean stable success on `val_setups` and `val_noisy` (`val_clean` as a check), 3 seeds per
  configuration, validation only; also recorded: on-policy action error (on the states the policy visits), steps
  against the expert, smoothness, offline action error.
* **Final evaluation**: the test and held-out suites run once, for the finalists of
  [`final/finalists.json`](final/finalists.json) (3 seeds each) and for the expert under the same monitor.

One question per stage, from the simplest network to the most complex (configurations: `ablation/stage_<stage>.json`):

| Stage | Question | What varies |
|---|---|---|
| A | inputs and gripper loss | MLP 2 x 256 with `raw` or `rel` inputs, squared error or cross-entropy on the gripper |
| B | data and size | no round 9 rows, clean rollouts only, 10 % or 30 % of the training scenes, MLP 2 x 64 or 3 x 512 |
| C | action chunking | MLP with K = 1, 4, 8, 16; for K = 8 the execution `ens`, `ens:0.5`, `first`, `open:4`, `open:8` |
| C2 | chunk targets and open-loop horizon | chunk positions after the first trained on clean rollouts only (`--chunk-future-origins 0`); `open:2`, `open:4` |
| D | memory | GRU over the last 8 or 16 states, one action |
| E | transformer with chunking (ACT-style) | 8 or 16 states; one action, or K = 4 or 8 played with `open:4`; ensembling and replanning every step as checks |
| F | DAgger (`dagger.py`) | 3 iterations from the stage A MLP, against a data-volume control in which the expert drives the same rollouts |

## How to rebuild and rerun

Requirements: the simulator venv of the OpenJev tests
([setup](../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/README.md)), the OGBench dataset
`cube_single_expert.h5` under `$STABLEWM_HOME/datasets/ogbench/` (default `datasets/stablewm-data/` at the repository
root) and a venv with matplotlib for the figures ([experiment 5](../experiments/5.router-confidence-network/README.md)).
The scripts import the simulator code of experiment 5 (rounds 3, 5 and 8) without editing it. `relabel_round9.py`
reads the round 9 runs, which are not tracked: regenerate them first with `generate_v9.py` (batches `night1` to
`night6`, [round 9 README](../experiments/5.router-confidence-network/10.training-round-9/README.md)); without them
the sets hold no round 9 rows and differ from those of the study.

```bash
# Command Breakdown:
# cd model-continuous-policy-network -> this folder, from the repository root; every later command runs here
# V=...                          -> shell variable: the Python of the shared simulator venv
# export MUJOCO_GL=egl           -> headless MuJoCo rendering (EGL) for every later command of this shell
# --workers 6                    -> in every script below: 6 parallel simulator processes (defaults differ per script)
# $V make_manifest.py            -> scene split and rollout list: manifest/manifest_v1.json (defaults = the study's)
# $V make_eval_suites.py         -> the closed-loop suites built from it: manifest/eval_suites_v1.json
# $V generate.py --manifest v1   -> every rollout of manifest_v1.json, driven by the expert, into generated/v1/
# $V relabel_round9.py           -> expert labels on the stored round 9 states: round9/<split>.npz and <split>_runs.json
# $V build_sets.py --manifest v1 -> merge generated/v1/ and round9/ into sets/ (count table: sets/summary.md)
# $V evaluate.py --expert        -> the expert under the stop monitor (expert_reference/), read by results.py
#   --suites val_clean val_setups val_noisy -> on the three validation suites
# $V run_stage.py --stage A      -> stage A (ablation/stage_A.json): train every configuration and seed (3 at a time on
#                                   the GPU), evaluate on the validation suites, run results.py; finished work is
#                                   skipped. Stage order: A, B, C, C2, D, E (later stages reuse earlier runs)
# $V dagger.py                   -> stage F: DAgger runs F_mlp-dagger-it<k> and control runs F_mlp-ctrl-it<k>
#   --base A_mlp-rel-bce --tag mlp -> start from the stage A runs; name prefix of the new runs
#   --iters 3 --per-iter 500     -> 3 iterations, each with 500 train_setups and 500 train_noisy rollouts
#   --seeds 0 1 2                -> one DAgger chain and one control chain per seed
# $V final_eval.py               -> finalists and expert on the test and held-out suites: final/results_final.md, .csv
# $V results.py                  -> validation tables: ablation/results.md, results_runs.csv, results_configs.csv
# W=...; $W figures.py           -> a venv with matplotlib (experiment 5): ablation/figures/*.png and final/final.png
cd model-continuous-policy-network
V=../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
export MUJOCO_GL=egl
$V make_manifest.py
$V make_eval_suites.py
$V generate.py --manifest v1 --workers 6
$V relabel_round9.py
$V build_sets.py --manifest v1
$V evaluate.py --expert --suites val_clean val_setups val_noisy --workers 6
$V run_stage.py --stage A --workers 6
$V dagger.py --base A_mlp-rel-bce --tag mlp --iters 3 --per-iter 500 --seeds 0 1 2 --workers 6
$V final_eval.py --workers 6
$V results.py
W=../experiments/5.router-confidence-network/.venv/bin/python
$W figures.py
```

Optional (Linux, systemd): detached jobs under one shared memory cap; each simulator worker grows to about 0.8 GB.

```bash
# Command Breakdown:
# mkdir -p logs                  -> create logs/ for the output file (-p: no error if it exists)
# systemctl --user set-property --runtime policy.slice MemoryMax=10G MemorySwapMax=0
#                                -> a user slice whose processes share at most 10 GB and no swap, until the next reboot
# setsid nohup ... &             -> new session, keeps running when the terminal closes, runs in the background
# systemd-run --user --scope --slice=policy.slice -> run the job inside that slice, under its memory cap
# env MUJOCO_GL=egl $V run_stage.py ... > logs/stage_A.out 2>&1 -> the plain command; output and errors to a file
mkdir -p logs
systemctl --user set-property --runtime policy.slice MemoryMax=10G MemorySwapMax=0
setsid nohup systemd-run --user --scope --slice=policy.slice env MUJOCO_GL=egl $V run_stage.py --stage A --workers 6 > logs/stage_A.out 2>&1 &
```

## Files

| File | Role |
|---|---|
| [common.py](common.py) | light scenes (any dataset episode, one simulator per process), raw observation, expert, noise, stop monitor, the staged loop `run_episode` |
| [make_manifest.py](make_manifest.py), [make_eval_suites.py](make_eval_suites.py) | scene split and rollout list; closed-loop suites (`manifest/`) |
| [generate.py](generate.py), [relabel_round9.py](relabel_round9.py), [build_sets.py](build_sets.py) | expert rollouts (`generated/v1/`); expert labels on the round 9 states (`round9/`); the five sets (`sets/`) |
| [policy_lib.py](policy_lib.py), [train.py](train.py) | input features, networks, closed-loop actor, chunk execution; behaviour cloning on `sets/train.npz` with offline validation (`train_runs/<stage>_<name>_seed<seed>/`) |
| [evaluate.py](evaluate.py), [final_eval.py](final_eval.py) | closed-loop evaluation of runs or of the expert; the finalists on the test and held-out suites (`final/`) |
| [run_stage.py](run_stage.py), [dagger.py](dagger.py) | one ablation stage (trainings, then validation suites); DAgger and its control (stage F) |
| [results.py](results.py), [figures.py](figures.py) | ablation tables; figures of the ablation and of the final evaluation |
| [ablation/stage_A.json](ablation/stage_A.json) to [stage_F.json](ablation/stage_F.json), [final/finalists.json](final/finalists.json) | configurations and seeds of each stage (A, B, C, C2, D, E, F); the finalists (configuration, seeds, chunk execution, reason for the choice) |
| [train_runs/A_mlp-rel-bce_seed0/](train_runs/A_mlp-rel-bce_seed0/config.json) | the run used by the model comparison: `config.json` (options, input statistics), `model_best.pt`, `summary.json` (offline validation metrics) |

**Outputs.** The commands above recreate these git-ignored outputs: `manifest/`, `generated/`, `round9/`, `sets/`,
`expert_reference/`, `logs/`, the other runs of `train_runs/` (and the kept run's `model_last.pt`, `history.csv` and
`eval/`), `ablation/results*`, `ablation/progress_*.log`, `ablation/figures/`, `final/results_final.*` and
`final/final.png`. A run with a `summary.json` is not retrained, so stage A reuses the tracked run for seed 0.
