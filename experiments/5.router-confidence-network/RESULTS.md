# Experiment 5: results and omitted outputs

This file keeps the key findings of the nine training rounds. The run outputs behind them are not in the repository;
the scripts recreate them (see [README.md](README.md) and the round READMEs).

## What is not in the repository, and why

The outputs below were removed because they are large, generated, and reproducible from the tracked code, manifests
and dataset. The shipped gate and the round 9 datasets are enough to run, retrain and evaluate the final system.

| Omitted output | Size | How it is recreated |
|---|---|---|
| Rollouts and dry runs of rounds 2 to 9 (`runs/`, `runs_dry/`, `pilot/`) | 4.0 GB, 11,632 files | the generator of each round, from the tracked manifests (simulator and router on the GPU) |
| Training runs of rounds 1 to 9 (`train_runs/`: checkpoints of every epoch, telemetry, curves) | 1.7 GB, 11,476 files | the training scripts; one trimmed round 9 run (the gate) is kept |
| Intermediate datasets v1 to v7 and their summaries | 80 MB | the dataset builder of each round |
| Generated reports: evaluations, label audits, coverage reports, per-run labels, templates, figures | 20 MB | the evaluation and report scripts |
| Router answers of the round 1 dataset (`1.dataset/router/`) | 14 MB | `1.dataset/run_router.sh` (about 2 GPU hours) |
| Logs (`*.log`, `*.out`, `logs/`) | 3 MB | written by every script |
| Expert records (`1.dataset/records/`, `4.training-round-3/episodes/`) | 96 MB | `4.training-round-3/prepare_episodes.py`, identical apart from the timestamp (git-ignored, kept locally) |

## Final gate (round 9)

The shipped gate is `F-gru-h16-dec64-lr3e4-sum`, seed 1: a GRU over the last 16 steps, a decision part of 64-32,
learning rate 3e-4 and the four hand-made history summaries (22,722 parameters), checkpoint chosen by `smooth10`
(epoch 30), threshold 0.225 (90 % recall on validation). Its scores in `10.training-round-9/eval/eval_runs.csv`:

| Set | Rows (problem windows) | AP | Recall at the threshold |
|---|---|---|---|
| Validation | 366 (106) | 0.892 | 0.91 |
| Test (held-out set 2) | 431 (117) | 0.818 | 0.80 |
| Synthetic two-cube (held-out set 1) | 82 (30) | 0.896 | 0.90 |
| Stuck runs (held-out set 3) | 17 (16) | - | 0.81 |

Re-scoring the tracked gate on the tracked datasets reproduces these values to within 0.001 (CPU against GPU
rounding).

Key takeaways:

* **Data from volume.** 570 router runs in six batches, mostly at the severe level, gave the training set 1,179 rows
  (316 problem windows) and the validation set 366 rows (106). The level of a disturbance setup mattered much more than
  the setup itself.
* **History matters more than the network type.** On validation, the current-state MLP stays at 0.79 to 0.82 AP
  whatever its size; the same MLP with the four history summaries reaches 0.87, as high as the best GRU. GRU AP grows
  with the history length from 0.830 (4 steps) to 0.871 (16) and 0.877 (32), then stays flat up to 64 steps.
* **Calibration needs care.** The training loss reaches almost 0 within about 50 epochs and the validation log loss
  then rises while the validation AP stays flat; a lower learning rate (3e-4) keeps the log loss at 0.36 to 0.50.
  Per-type weights help the weakest failure type (slow) without changing the overall AP.
* **Held-out scores** (mean of 5 seeds). Every network loses 0.05 to 0.11 AP from validation to test. On test the GRU
  with summaries (0.816), the plain GRU (0.831) and the MLP with summaries (0.809) are close; the LSTM (0.753) and the
  plain MLP (0.704) trail. On the synthetic two-cube scenes the step history transfers best (GRU with summaries 0.857,
  MLP with summaries 0.750). The GRU with summaries has the best calibration on every set (test ECE 0.067).
* **Limits.** The positive sets stay small (17 slow windows on validation), the gate only covers the grasp phase, and
  the stuck set holds 16 problem windows from 6 runs.

## Earlier rounds

### Dataset and round 1: expert replays

* The router was asked on 98 expert episodes (7,297 rows in 1 h 54 min). Under the strict rule-disagreement label
  only 20 rows are positive (0.27 %): train 10, validation 8, test 2.
* The network (18,370 parameters) ranks well (validation AUROC 0.969, AP 0.878) but is poorly calibrated at 0.5
  (recall 2 of 8). It memorizes its 10 training positives. On test it catches 2 of 2 with no false alarm, which is too
  few positives to claim more.
* A logistic regression on the same features catches every positive with a few false alarms. The router's own
  probabilities are useless as a detector: it is as confident when wrong (p 0.95 to 0.97) as when right.
* The yaw head reproduces the geometric target (0.42 degrees per step of error on validation, 0.66 on test).
* In the closed loop (test 10 of the OpenJev experiment) the round 1 flag never fires: 0 escalations in 6 runs.

### Round 2: perturbed replays

* 31 perturbed replays (38 GPU minutes) add states the expert never visits. Perturbed rows are positive four times
  as often as replay rows (29 positives, 1.2 %), mostly off-centre closes and ties after a drop.
* On the perturbed test split round 2 catches 10 of 11 positives with 1 false alarm (AUROC 1.000, AP 0.984); round 1
  catches 1 of 11 (AUROC 0.516). The logistic regression stays the strongest ranker (11 of 11, AP 0.992).
* The yaw error falls by a third to a half (test 0.40 degrees per step, against 0.66).
* In the closed loop, one cube: 10 escalations, all real mistakes. Two cubes: 15 escalations, all false alarms; the
  two-cube scene is out of distribution for rounds 1 and 2. The remaining misses are one-axis answers that differ by
  about one centimetre, below the rounding of the router's situation text.
* Caveat: the replay test episodes were also used during earlier router development, so the replay test split is not
  an untouched system test.

### Round 3: outcome-based target on the stage 13 loop

* 540 rollouts with injected disturbances (43,358 steps, about 11.5 GPU hours). 532 end in a stable completion: the
  router recovers from most injections, so failures come from loops and slow retries.
* Dataset v3 has 71 features; usable / positive rows: train 17,571 / 613, validation 4,732 / 44, test 4,596 / 15,
  final pool 1,852 / 46. The rule flag and the outcome target are unrelated: 90 % of the rule flags are not confirmed
  by the outcome, and 72 % of the outcome positives carry no rule flag.
* The MLP (mean of 3 seeds) reaches AP / AUROC 0.260 / 0.923 on validation, 0.193 / 0.846 on test and 0.208 / 0.916 on
  the final pool, far above the baselines (AUROC 0.46 to 0.52 for the rule flag used as a detector). The MLP with
  hand-made history summaries reaches 0.341 AP on validation.
* Thresholds chosen on 44 validation positives transfer badly; two-cube positives of the final pool are missed at the
  chosen thresholds (recall 0).
* In the closed loop (test 14) the network intervenes 0 times on the four scenes the router completes, and flags 63
  steps of the one looping scene (56 confirmed positives), the first of them 62 steps after the first positive.

### Round 4: GRU memory

* The GRU over 16 steps overfits quickly (training loss below 0.05 while the validation loss climbs from 0.6 to 7 or 8)
  and does not improve the ranking on validation or test (AP 0.13 against 0.26 on validation). A regularized GRU has
  the best final-pool AP of rounds 3 and 4 (0.38).
* In the closed loop the GRU flags the looping scene 4 steps after the first positive, against 62 steps for round 3:
  the one case where the memory makes a measured difference. It still makes 0 interventions on the four stable scenes.
* Variant settings: `r4h8` and `r4h32` use histories of 8 and 32 steps; `r4reg` uses GRU hidden 16, dropout 0.3,
  weight decay 1e-2 and learning rate 3e-4; `r4regh8` is `r4reg` with history 8; `r4rule` trains on the rule flag.
  The validation-selected run was `r4h8` seed 0 (AP 0.182).

### Round 5: template-driven expansion

* Mined failure mechanisms: a hold lost at the start of the lift (`hold_lost_slip`: the hold registers at a closure of
  about 0.52 while a firm grip reads 0.56), an oscillation in the descent band, and pushed cubes. A lift that starts
  before the grip is firm is no longer counted as a failure.
* 537 variants in batches 1 and 2 (285 and 252; about 0.55 GPU minutes per variant) gave 3,089 usable training windows
  (330 positive) and 1,182 validation windows (121 positive).
* Retraining (validation AP, mean of 3 seeds; round 3 rollouts only, up to batch 1, up to batch 2): MLP 0.352, 0.432,
  0.469; GRU with history 8 0.451, 0.553, 0.571 (best); GRU with history 16 0.437, 0.534, 0.542. Batch 1 brought a
  consistent gain, batch 2 stayed within the seed spread.
* Limits: recall 0.35 on `hold_lost_slip`; the validation split changed with batch 2; no test or final evaluation.

### Round 6: mechanism detectors and grasp-only training

* Two detectors (repeated unsuccessful grasping, lift-lower placement loops) show that most chains and loops resolve:
  235 of 241 training retry chains recover, and 191 of the 195 training placement episodes with a loop end with the
  cube placed. One generator produced 51 of the 94 training placement-loop problems.
* Under labels v5.0 the progress reference restarts at every new attempt, so a long failing chain can read as progress;
  such windows are marked ambiguous and left out of the rows.
* The scene-level split `split_v6` (59 / 19 / 20 episodes) cannot spread the placement loops: 48 of the 64 problematic
  loop runs sit on five scenes. The planned placement-loop variants were never run, so no network was trained on
  placement loops.
* Grasp-only training (71 training and 11 validation positives): GRU with history 8 reaches validation AP 0.49 ± 0.05
  (AUROC 0.82), the MLP 0.37 ± 0.05 (AUROC 0.64, 68 % false alarms). With 11 validation positives, one window weighs
  9 % of the recall.

### Round 7: a larger grasp-retry dataset

* A trial of 11 grasp setups kept four (`edge_twist_grasp`, `nudge_at_close`, `corner_grasp_stack`, and `high_grasp`
  by the fallback rule); the main run completed 604 of 657 variants in 443 minutes.
* The setups produce many failed grasps (145 in 532 training attempts), but the router usually succeeds on the next
  attempt. Problematic windows grew from 71 to 121 in training and from 11 to 45 in validation.
* Validation (233 windows, 45 problematic, mean of 3 seeds): GRU with history 8 AP 0.61 ± 0.00 (AUROC 0.86), MLP
  0.55 ± 0.02 (AUROC 0.84); the round 6 networks reach 0.38 and 0.27 on the same rows. Slow failures stay weak (GRU
  recall 37 ± 38 % on 10 windows). These values are optimistic: the epoch and threshold were chosen on the same rows,
  and the test split was not scored.

### Round 8: repeated disturbances, run labels and held-out sets

* The round 7 networks fit their training rows almost perfectly (AP 0.96 to 0.97) but reach only 0.55 to 0.61 on
  validation. Round 8 disturbed every new grasp to produce longer failure chains and more slow failures.
* Three trials failed their pass rules, which were fixed in advance: the router recovers most bad grasps (trial 1: 0.10
  problem windows per run against 0.19 for the round 7 baseline), and no new setup raised the failure rate much above
  the trial 2 setups. Conclusion: more failures had to come from the volume of the setups that already work (round 9).
* Run labels of 1,302 development runs: 806 without a failed grasp, 376 recovered, 89 fast and 25 slow true failures.
  Slipped grasps have a median twist of 32 degrees with the cube 1.1 cm from the pad centre (10 degrees and 0.3 cm for
  successful grasps); stuck two-cube chains come from closes about 1 cm too high.
* Held-out sets for round 9: a synthetic two-cube set on episodes 98 to 100 (66 runs), the test split of `split_v6`
  (166 runs, 19 true failures) and the stuck runs. The final pool (episodes 101 to 130) stays closed.

## Reproducing

* Final gate: [10.training-round-9/README.md](10.training-round-9/README.md) (training, ablation, evaluation) and
  `calibrate_gate.py` of the adaptive reasoning system for the threshold.
* Earlier rounds: each round README lists the generation, dataset, training and evaluation commands; regeneration
  needs the expert records, the simulator venv and the router (see [README.md](README.md)).
