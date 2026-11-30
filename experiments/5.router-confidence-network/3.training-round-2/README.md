# Round 2: training on perturbed replays

[Experiment README](../README.md) · Data: [1.dataset](../1.dataset/README.md) · Round 1: [2.training-round-1](../2.training-round-1/README.md)

Expert replays never show the states where the router failed in the closed loop of test 9: a close that caught
nothing, fingers opening away from the target, a cube pushed off centre. Round 2 generates such states in the
simulator, asks the router at each of them, appends the rows to the round 1 table (`dataset_v2`) and trains the same
network with the same recipe, reusing round 1's [train.py](../2.training-round-1/train.py) and [evaluate.py](../2.training-round-1/evaluate.py).

| Script | What it does |
|---|---|
| [generate_perturbed.py](generate_perturbed.py) | Perturbed replays in the simulator; the router is asked and scored at every visited state |
| [run_generate.sh](run_generate.sh) | Runs the generator on three pools: 19 episodes of the round 1 training split, 5 of its validation split, 7 of its test split |
| [build_dataset_v2.py](build_dataset_v2.py) | `dataset_v1` rows (source `replay`) plus one row per judged state of the perturbed runs (source `perturbed`) |

**Perturbed replays.** The simulator starts from the stored first state of a dataset episode and the stage 8 rules
drive the loop (the rule policy of test 9, setup 1) while a plan of perturbations is injected. The router (OpenJev-4B,
4-bit) is asked and scored at every visited state, but the applied action is always the rules' or the injection's, so
every state is one the rules can label. A run stops when the task is finished, after 250 steps, or after 12 steps
without progress. The plans `early_close,drop` and `offcentre_close,drop` alternate along the episode list, with push
directions and drop timing seeded by the episode id. A perturbed row takes the split of its pool, except that the test
pool forms its own split, `test_perturbed`, so the replay test split of round 1 stays unchanged.

| Perturbation | When | What is injected |
|---|---|---|
| `early_close` | first "lower the gripper onto the cube" state with the cube 1.2 to 2.5 cm below the gripper reference | one sideways push of 0.5 (about 1 cm, random direction), then six steps of "close" |
| `offcentre_close` | first "close the gripper on the cube" state | one sideways push of 0.7 (about 1.5 cm), then six steps of "close" |
| `drop` | cube carried high toward the target, probability 0.3 per eligible step | three steps of "open" |

## How to run

From the experiment folder. The generator runs in the test 9 venv of the OpenJev experiment, needs the GPU free of
other router processes and reads the expert records rebuilt in [1.dataset](../1.dataset/README.md). The other steps
use the experiment venv.

```bash
# Command Breakdown:
# bash 3.training-round-2/run_generate.sh    -> the three pools (about 40 minutes on the GPU): runs go to 3.training-round-2/runs/,
#                                               each pool's output to 3.training-round-2/generate_<pool>.out (the generator
#                                               alone takes --episodes, --plans, --seed; --no-router is a dry run without the model)
# .venv/bin/python 3.training-round-2/build_dataset_v2.py -> builds dataset_v2 with the experiment venv
#   --name v2                                -> output names dataset_v2.{npz,csv} and dataset_v2_summary.json
#   --runs 3.training-round-2/runs/*/*.json  -> the JSON of every perturbed run (base table: 1.dataset/dataset_v1.npz)
# .venv/bin/python 2.training-round-1/train.py -> the round 1 training script, on the round 2 table (--dataset)
#   --name v2 --out-dir 3.training-round-2/train_runs --tensorboard
#                                            -> run folder 3.training-round-2/train_runs/<stamp>_v2/, with TensorBoard events
# .venv/bin/python 2.training-round-1/evaluate.py -> scores one run (the --run pattern must match one folder)
#   --run <folder>                           -> the round 2 run (train_runs/*_v2), then the round 1 run (runs/*_v1)
#   --dataset ... --split test_perturbed     -> the perturbed test split of dataset_v2 (also: test, val)
bash 3.training-round-2/run_generate.sh
.venv/bin/python 3.training-round-2/build_dataset_v2.py --name v2 --runs 3.training-round-2/runs/*/*.json
.venv/bin/python 2.training-round-1/train.py --dataset 3.training-round-2/dataset_v2.npz --name v2 --out-dir 3.training-round-2/train_runs --tensorboard
.venv/bin/python 2.training-round-1/evaluate.py --run 3.training-round-2/train_runs/*_v2 --dataset 3.training-round-2/dataset_v2.npz --split test_perturbed
.venv/bin/python 2.training-round-1/evaluate.py --run 2.training-round-1/runs/*_v1 --dataset 3.training-round-2/dataset_v2.npz --split test_perturbed
```

## Outputs

All git-ignored; the commands above recreate them. `runs/<stamp>_episode-<id>_seed-<s>/`: one JSON (per visited
state: perception, router view and answers, labels, applied action and its source, perturbation tag) and one log per
run; `generate_<pool>.out`: the generator output per pool. `dataset_v2.{npz,csv}`, `dataset_v2_summary.json`,
`build_dataset_v2_<stamp>.log`: the table (layout of `dataset_v1` plus the columns `source`, `perturbation`, `run`).
`train_runs/<stamp>_v2/`: as a round 1 run.

Results of round 2 against round 1: [../RESULTS.md](../RESULTS.md). The closed-loop test of both checkpoints is
[test 10](../../2.system-1-model-router-openjev/tests/10.test_confidence_network/README.md) of the OpenJev experiment.
