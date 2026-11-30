# Adaptive reasoning system: results and omitted outputs

Checks and results of the adaptive reasoning system (router + confidence gate + LeWM / CEM). The runs and logs behind them are
not in the repository; [README.md](README.md) gives the commands (`chains/*.txt` with `run_chain.sh`) that recreate them.

## What is not in the repository, and why

| Omitted output | Size | How it is recreated |
|---|---|---|
| Runs of every design and batch (`runs/`: reference, design v1, design v2, threshold sensitivity, batch v2, batch v2 with the larger search, batch v3; run and pair tables) | 101 MB, 661 files | `run_chain.sh` with the chain files (the README lists the options that reproduce designs v1 and v2) |
| Test results (`tests/results/`) | 2 MB, 31 files | the four tests |
| Logs (`logs/`: per run the peak memory and duration) | 0.6 MB, 26 files | `run_chain.sh`, the tests |
| Report material (`report_tables/`) | 0.1 MB | not recreated |

## Checks

All checks pass; `test_gate.py` (with the trimmed gate run, before the round 9 rollouts were removed) and
`test_branches.py` were run again during the repository cleanup and passed.

* **Gate**: the threshold and validation AP of the five seeds are reproduced through the gate's own scoring path
  (within 1.4e-4 and 7e-5); the on-line path reproduces the 620 training rows of the 235 round 9 runs exactly
  (features, summaries, history window and score, largest difference 0).
* **Regression**: with the gate in shadow mode, the loop of the adaptive reasoning system is identical to the stored test 14 runs state by
  state (one cube on episode 101: 60 states; two cubes on episodes 99 + 100: 122 states).
* **World model**: strict load (303 tensors, 18.0 M parameters); the embeddings of 256 dataset frames are close to a
  standard Gaussian (mean 0.07, standard deviation 0.998); the predictor's latent error at t+15 is 0.75, against 68.9
  for copying t+10 and 110.6 with another clip's actions. On the upstream evaluation protocol (10 starts, goal 25 steps
  ahead, 50-step budget) the box-constrained CEM reaches 9 of 10 and the upstream solver 8 of 10, as upstream; 4 of the
  10 starts are already inside the success ball, so a zero action also gets 4. A plan takes 2.0 to 2.6 s with 300 CEM
  samples and 5.6 s with 900.
* **Branches** (scripted router, episode 101): System 1 branch, world-model branch, shadow equal to router_only (70 of 70
  identical steps), bounded hand-over (the exact branch pattern) and action box (largest planned value 0.83 to 0.96
  across runs, none clipped).

## Planner on hard starts

On 30 dataset starts where the cube moves at least 4 cm, LeWM + CEM reaches 18 of 30 goals (60 %, box-constrained CEM;
upstream solver 16): 14 of the 16 goals with the cube on the table, but only 4 of the 14 goals where the cube has to be
grasped and held in the air, which is what a grasp retry needs. A three times larger search (900 samples, top 90)
reaches 22 of 30 and 7 of 14 lifted-cube goals, at 5.6 s per plan instead of 2.0 s.

## Design versions

* **v1** (scope `grasp`, unbounded hand-over, upstream CEM): the smoke runs lost 2 of the 3 disturbed scenes and the
  clean episode 102, all completed by System 1 alone. Causes: the `grasp` scope includes first attempts that go well,
  which the gate never saw in training; once the world model has acted, the gate's history holds actions it never saw,
  its scores stay high and nothing bounds the hand-over; the CEM's predicted cost (mostly 2 to 7) was far below the
  real latent distance to the goal (150 to 400), and the plans used action values up to 4.4 while the training actions
  stay in [-1, 1].
* **v2** (scope `retry`, at most 3 plans in a row then 12 System 1 steps, CEM candidates kept inside [-1, 1], upstream
  search of 300 samples): the four smoke scenes all finish, two identical to System 1 alone, two slower with a
  hand-over.
* **v3** (v2 with 900 samples and the best 90 kept): the current defaults, chosen on the planner diagnostic above.

## Paired batches against System 1 alone

Each scene runs twice with the same seed and disturbance (severe grasp failures of the round 3 generator): System 1
alone (gate in shadow mode) and the adaptive reasoning system; the two runs are identical up to the first hand-over.

| Batch | Pairs | System 1 alone stable | Adaptive reasoning system stable | Pairs with a hand-over | Lost | Rescued | Extra steps when both stable (mean) |
|---|---|---|---|---|---|---|---|
| v2, episodes 105 to 112 | 24 | 24 | 18 | 14 | 6 | 0 | +19.0 (8 pairs) |
| the 14 hand-over scenes of that batch, rerun with the v3 search | 14 | 14 | 13 | 14 | 1 | 0 | +23.5 (13 pairs) |
| v3, fresh episodes 113 to 120 | 24 | 24 | 22 | 11 | 2 | 0 | +37.4 (9 pairs) |

In the v3 batch, episode 116 starts already solved, so its three pairs succeed in both modes without any action.

Key takeaways:

* **The computed path never rescued a scene.** It loses scenes and costs steps: a hand-over still costs steps in 11 of
  the 13 completed pairs of the rerun, and its two faster pairs are scenes where System 1 alone was slow (247 and 88
  steps).
* **The larger search loses fewer tasks** (1 of 14 instead of 6 of 14 on the same scenes) but does not remove the
  slowdown; on fresh scenes it lost 2 of 11 hand-over pairs.
* **How plans fail**: plans that should lift the cube drag it along the table toward the goal frame (the expert carrying
  it) until the stall rule stops the run, or open the fingers; long hand-overs come with many extra grasp attempts (up
  to 28 against 6), so the world model disturbs grasps rather than fixing them.
* **What the gate rejects**: over the 204 plans of the v2 batch, the rejected router proposal agreed with the rule
  label in 84 % of the cases, and the median gate score at a hand-over was 0.70. Stricter validation thresholds (0.4703
  and 0.6595) removed the long hand-over of one smoke scene (88 steps, as System 1 alone) but not the other.

## Memory and time

* GPU: the router takes about 4.3 GB of the 8 GB; LeWM and the CEM add about 0.5 GB in the loop.
* RAM: the router process peaks at 6.4 to 6.9 GB of resident memory, mostly file-backed pages of the model weights; under
  a 6 GB cap the kernel reclaims them and no run was stopped.
* Time per plan in the loop: 2.0 to 2.6 s with 300 samples, 5.6 to 5.9 s with 900. A run with many hand-overs is
  several times slower than System 1 alone (see the model comparison for per-step times).

## Limitations

1. The computed path is weaker than System 1 at grasping; the planner reaches 4 of 14 lifted-cube goals of the dataset
   (7 of 14 with the larger search), while the router recovers most failed grasps on its own.
2. The goal is a frame of the scene's own expert episode: when the cube has moved away from where the expert found it,
   the goal still shows the expert's cube position. There is no goal for two cubes and the LeWM checkpoint is
   single-cube, so two-cube scenes run in shadow or router_only mode only.
3. The gate was trained on grasp-retry windows only; outside them it saturates, so it acts only inside a scope, and the
   default `retry` scope gives up 37 of the 250 problematic training windows. Placement loops are outside its domain.
4. The default threshold (90 % validation recall) has a validation precision of 0.63 and is chosen on validation rows,
   then applied to every step of a closed loop, a different distribution. After a hand-over the gate's history holds
   world-model actions that no training window contains.
5. A rejection says "the next 12 steps under System 1 are likely to be problematic", a proxy label; no data shows that
   handing over helps.
6. The CEM runs on the GPU and is not bit-reproducible; the router and the simulator are deterministic, so runs are
   identical up to the first plan.
7. Small samples: 4 smoke scenes, 2 threshold scenes, 30 planner starts and two batches of 24 pairs with one seed each.
