# Continuous policy network: results and omitted outputs

Key results of the baseline study. The data, runs and tables behind them are not in the repository;
[README.md](README.md) gives the commands that recreate them.

## What is not in the repository, and why

The outputs below are large and generated; the tracked code, stage files and finalist list recreate them. Only the run
used by the model comparison is kept.

| Omitted output | Size | How it is recreated |
|---|---|---|
| Copy of the round 9 runs of experiment 5 (`round9_source/`) | 268 MB | `generate_v9.py` in experiment 5 (the code now reads that folder directly) |
| Training runs (`train_runs/`: 80 other runs, plus `model_last.pt`, `history.csv` and `eval/` of the kept run) | 198 MB | `run_stage.py`, `dagger.py` |
| Expert rollouts, relabelled round 9 states and the training sets (`generated/`, `round9/`, `sets/`) | 61 MB | `generate.py`, `relabel_round9.py`, `build_sets.py` |
| Expert evaluations (`expert_reference/`) | 13 MB | `evaluate.py --expert` |
| Ablation and final tables, figures, logs, report material | 3 MB | `results.py`, `final_eval.py`, `figures.py` |
| Rollout manifest and evaluation suites (`manifest/`) | 6 MB | `make_manifest.py`, `make_eval_suites.py` (identical output; git-ignored, kept locally) |

## Data

| Set | Scenes | Rollouts | Rows | Expert stable success |
|---|---|---|---|---|
| train | 1,668 | 5,286 | 367,153 | 5,003 of 5,004 |
| val | 214 | 552 | 38,678 | 428 of 428 |
| test | 216 | 596 | 42,685 | 431 of 432 |
| heldout_two_cube | 121 | 242 | 36,813 | 234 of 242 |
| heldout_failures | 191 | 382 | 30,699 | 382 of 382 |

The training rows come from clean and noisy expert rollouts plus the 570 relabelled round 9 runs (whose own actions are
never used as labels: on router-driven rows the router's action and the expert label differ by 0.45 to 0.75 per
component). The round 9 rows come from only 94 scenes, against 2,000 new ones.

## Headline

**A plain MLP already imitates the expert at its level on single-cube scenes**: 100 % of the clean test scenes, 99 %
after a severe round 9 setup, 99.5 % with noise on its commands and 98.7 % on held-out set 2 (the expert: 100, 100,
99.5 and 100 %). The data and the inputs made it work, not the architecture: relative inputs, a cross-entropy gripper
head, the noisy rollouts and the round 9 states. **The real gap is the held-out two-cube stacking**, never trained on:
74 to 87 % for the finalists against 97.5 % for the expert, with a large spread between seeds (60 to 94 %).

## Ablation (validation only, 3 seeds; score = mean of `val_setups` and `val_noisy`)

* **A, inputs and gripper loss**: relative inputs with a cross-entropy gripper head score 0.997 ± 0.002 (raw inputs
  0.986). The relative inputs cut the on-policy move error by a factor of 8. The offline error ranks the
  configurations wrongly: the configuration with the lowest offline move error has the lowest score.
* **B, data and size**: clean demonstrations alone are not enough (0.80 at best, 65 % on the setups); the noisy
  rollouts carry most of the robustness (0.80 to 0.986) and the round 9 states add the last part (0.974 to 0.994).
  More scenes help with a flattening curve (0.86, 0.95 and 0.997 at 10, 30 and 100 % of the training scenes).
* **C, action chunking**: chunking makes this policy worse, the more so the longer the chunk (0.997, 0.966, 0.921 and
  0.648 for K = 1, 4, 8, 16). The training target is the cause, not only the execution.
* **C2, clean futures and the open-loop horizon**: training the later chunk positions on clean rollouts and playing
  several actions per decision lift K = 4 to the level of the one-step MLP (0.996 against 0.997). The temporal
  ensembling of ACT is the weakest execution in every pair.
* **D, memory**: a GRU over the last 8 states cuts the offline action error by 40 % (0.994 ± 0.002) but does not
  change success; 16 states add nothing.
* **E, transformer**: the one-step transformer is the closest imitator (on-policy error 0.020, gripper disagreement
  1.8 %) with the same success as the MLP and the GRU (0.996 ± 0.004); chunking still does not beat one action.
* **F, DAgger**: no measurable gain on validation (every iteration and control between 0.988 and 0.997), because the
  base policy already finishes 97.7 to 99.0 % of the training setups it is run on.

## Final evaluation (test and held-out suites, mean ± standard deviation over 3 seeds)

| Finalist | test_clean | test_setups | test_noisy | heldout_two_cube | heldout_failures |
|---|---|---|---|---|---|
| Expert (reference) | 1.000 | 1.000 | 0.995 | 0.975 | 1.000 |
| MLP (`A_mlp-rel-bce`) | 1.000 ± 0.000 | 0.992 ± 0.008 | 0.995 ± 0.000 | 0.818 ± 0.062 | 0.987 ± 0.009 |
| MLP + chunking (`C2_k4-cleanfuture`) | 1.000 ± 0.000 | 0.989 ± 0.006 | 0.980 ± 0.006 | 0.862 ± 0.084 | 0.990 ± 0.004 |
| GRU-8 (`D_gru-h8`) | 1.000 ± 0.000 | 0.995 ± 0.004 | 0.997 ± 0.004 | 0.824 ± 0.162 | 0.992 ± 0.004 |
| GRU-16 (`D_gru-h16`) | 1.000 ± 0.000 | 0.995 ± 0.004 | 0.995 ± 0.007 | 0.851 ± 0.071 | 0.989 ± 0.008 |
| Transformer + chunking (`E_tr-h16-k4`) | 1.000 ± 0.000 | 0.995 ± 0.004 | 0.983 ± 0.006 | 0.873 ± 0.063 | 0.991 ± 0.005 |
| Transformer, one action (`E_tr-h16-k1`) | 1.000 ± 0.000 | 0.998 ± 0.002 | 0.997 ± 0.004 | 0.854 ± 0.061 | 0.998 ± 0.001 |
| DAgger (`F_mlp-dagger-it2`) | 0.998 ± 0.002 | 0.987 ± 0.005 | 0.994 ± 0.006 | 0.736 ± 0.047 | 0.983 ± 0.001 |
| DAgger control (`F_mlp-ctrl-it2`) | 1.000 ± 0.000 | 0.995 ± 0.004 | 0.998 ± 0.002 | 0.747 ± 0.130 | 0.992 ± 0.006 |

Rollouts per suite: `test_clean` 216, `test_setups` 209, `test_noisy` 216, `heldout_two_cube` 121,
`heldout_failures` 382. The model comparison uses the MLP, seed 0.

Key takeaways:

* **The selection transfers**: every finalist scores 98 to 100 % on the test suites, within about 1.5 points of its
  validation score.
* **Held-out set 2 (failures) is solved** (98.3 to 99.8 %): the round 9 setups that trouble the router are not hard for
  a policy that copies an expert who commands yaw.
* **Held-out set 1 (two cubes) is the real test of generalization**: the second cube goes on a target 5 cm above the
  table, a height no training target has; the offline error on these states is 2 to 4 times the test error. Seeds
  differ a lot (GRU-8: 94, 93 and 60 %), so the means of the six best finalists (82 to 87 %) are not distinguishable.
* **Failure modes**: most failures of the one-step MLP finish the motion with a stack that does not hold; chunked
  policies leave far fewer unstable stacks (12 and 17 against 42) but get stuck more often.
* **More single-cube data does not help the two-cube transfer**: DAgger and its control are the two lowest (74 and
  75 %).
* **Offline error is a poor guide**: across 108 validation runs the rank correlation between offline error and
  closed-loop score is -0.59 (-0.67 for the on-policy error); success under the shared stop monitor decides.

## Limits

* 3 seeds per configuration; the two-cube results vary by up to 35 points between seeds, so their means are indicative
  only.
* The stop monitor is a privileged rule shared by every policy (cube within 4 cm of the target, fingers open); the
  policy never decides that the task is over.
* One expert (the OGBench Markov oracle); its sharp phase switches explain the chunking results.
* The observation uses the simulator's cube pose (privileged), as the router's text does, and the policy learns from
  about 370,000 labelled states.
