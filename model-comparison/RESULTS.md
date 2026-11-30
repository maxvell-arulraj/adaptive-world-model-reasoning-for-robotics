# Model comparison: results and omitted outputs

Key results of the comparison and its three follow-up studies. The runs and generated tables behind them are not in
the repository; [README.md](README.md) gives the commands that recreate them.

## What is not in the repository, and why

The outputs below are large and generated; the tracked code and `scenes_v1.json` recreate them.

| Omitted output | Size | How it is recreated |
|---|---|---|
| Runs of the five models (`runs/`: summary, decisions, log and full rollout per scene) | 629 MB, 1,681 files | `run_all.sh` |
| Replay evaluation (`replay/`: tasks, runs with three CEM seeds, results) | 100 MB, 3,340 files | `replay_tasks.py`, `replay_run_all.sh`, `replay_analyse.py` |
| CEM 300 study (`cem300/`: reruns, two-cube replay, results) | 55 MB, 834 files | `cem300_run_all.sh` |
| Continuous-policy probe (`continuous_probe/`) | 24 MB, 428 files | `continuous_replay_eval.py`, `continuous_probe_analyse.py` |
| Result tables and figures (`results/`), logs (`logs/`), report figures (`report_figures/`) | 1 MB | `analyse.py`, `figures.py` |
| Goal frames and expert reference (`goals/`) | 85 MB | `make_goals.py` (git-ignored, kept locally) |

## Main comparison

420 runs (5 models x 84 scenes), none crashed. Three scenes start with the cube already on its target and every model
stops at step 0 with "finished"; they are left out, so the tables use 405 runs on 81 scenes: 57 one-cube scenes (43
clean, 14 disturbed) and 24 two-cube scenes. In 2 of the two-cube scenes cube 1 starts on its target, so only cube 2
has to move.

**Stable success**

| Model | One cube, clean | One cube, disturbed | Two cubes | All |
|---|---|---|---|---|
| Expert (OGBench oracle, reference) | 43/43 | 14/14 | 24/24 | 81/81 |
| Router alone (System 1) | 43/43 | 14/14 | 24/24 | 81/81 |
| Adaptive reasoning system (router + gate + LeWM / CEM) | 43/43 | 9/14 | 21/24 | 73/81 |
| Continuous policy (MLP) | 43/43 | 14/14 | 24/24 | 81/81 |
| LeWM + CEM | 0/43 | 0/14 | 0/24 | 0/81 |
| Fast LeWM + CEM | 0/43 | 0/14 | 0/24 | 0/81 |

The expert runs the clean scenes only. A disturbance fires only when its trigger state comes up: it fired in all 14
disturbed runs of both router systems, in 4 of 14 runs of the continuous policy (all 4 `early_close`, all stable) and
in none of the world-model runs, so the disturbed column is a real stress test only for the router systems.

**Time per step and per episode** (laptop GPU, RTX 2000 Ada 8 GB, one job at a time)

| Model | Step mean (ms) | Decision mean (ms) | Episode mean (s) | Steps per success |
|---|---|---|---|---|
| Router alone | 930.9 | 926.6 | 78.4 | 84.4 |
| Adaptive reasoning system | 1,026.5 | 1,022.2 | 113.0 | 89.1 |
| Continuous policy | 8.3 | 0.3 | 0.8 | 65.9 |
| LeWM + CEM | 416.3 | 413.5 | 122.8 (to the step cap) | - |
| Fast LeWM + CEM | 96.5 | 91.8 | 28.8 (to the step cap) | - |

The expert needs 57.8 steps per success on the same scenes. The world models plan on 1 step in 5 (LeWM about 2.07 s per
plan, fast LeWM about 0.46 s) and replay the plan on the other 4.

Key takeaways:

* **The router alone and the continuous policy solve every scene**; the continuous policy is about 100 times faster.
* **The adaptive reasoning system solves 73 of 81.** Its 8 losses are all scenes where the computed path took over; the
  computed path never saved a scene the router alone would have lost. Paired with the router alone: 61 scenes without
  a hand-over (same result), 5 faster, 7 slower, 8 lost.
* **Who decided**: the computed path executed 21.4 % of the steps but took only 5.2 % of the decisions (377
  world-model plans against 6,869 router proposals; one plan covers 5 steps). Hand-overs happened in 20 of 81 runs, all
  in disturbed or two-cube scenes. A hand-over step (router + gate + CEM 900 samples) takes about 6.6 s.
* **LeWM and fast LeWM never lift a cube.** The gripper starts 26 to 40 cm from the cube, and both planners close the
  fingers after a median of 4 to 5 steps, still 17 to 41 cm away; about 85 % of their steps command a close more than
  5 cm from the cube. A likely cause (not tested): the goal is the expert frame 25 steps ahead, which already shows the
  gripper at the cube, and one plan covers only 5 steps, so closing the fingers can bring the predicted image closer to
  the goal than moving the arm.
* **Why the adaptive reasoning system loses scenes**: after the first failed grasp the gate scores 96 % of the router's
  approach steps above its threshold, so every rejection hands over and the run falls into a fixed cycle of 3 plans and
  12 router steps up to the step cap. The computed-path plans then undo progress: 82 % of 152 approach plans end at
  least 1 cm farther from the cube, and 12 of 24 plans that start with a lifted cube drop it.

Limitations: LeWM and fast LeWM run on a full pick-and-place with the goal 25 steps ahead, while their own evaluation
uses a 50-step budget on a much shorter task (the replay evaluation below uses that protocol); the CEM settings are the
published ones (world models) and design v3 (adaptive reasoning system), without tuning; one seed per scene and model.

## Short-task replay evaluation

LeWM and fast LeWM on their own protocol: start from a saved state, goal = the state 25 executed steps later, 50-step
budget. The tasks are 25-step segments of the adaptive reasoning system's own runs, so the adaptive reasoning system reaches every goal
by construction: this is a cost comparison, and the world models' goal attainment is a diagnostic, not a success rate.
One cube: 89 tasks (93 segments, 4 left out because the goal was already met at the start). Two cubes: 142 tasks (154
segments, 12 left out).

**Goal reached within the budget** (CEM seed 42; continuous policy without the goal image as input)

| Tasks | System | Within 25 steps | Within 50 steps |
|---|---|---|---|
| One cube (89) | LeWM + CEM | 7 (8 %) | 17 (19 %) |
| One cube (89) | Fast LeWM + CEM | 10 (11 %) | 30 (34 %) |
| One cube (89) | Continuous policy | 65 (73.0 %) | 77 (86.5 %) |
| Two cubes (142) | LeWM + CEM | 17 (12 %) | 23 (16 %) |
| Two cubes (142) | Fast LeWM + CEM | 20 (14 %) | 30 (21 %) |

**Computation over the first 25 steps** (mean): one cube, adaptive reasoning system 23.43 s, LeWM + CEM 2.10 s, fast LeWM + CEM
0.54 s; two cubes 26.93 s, 2.10 s and 0.57 s. The adaptive reasoning system computes 11 to 13 times longer than LeWM + CEM and
44 to 47 times longer than fast LeWM + CEM, because it asks the router at every step (about 0.94 s), while one
world-model plan covers 25 steps.

Key takeaways:

* **Shorter tasks do not make the world models reliable**: even with 50 steps for a goal 25 steps away they reach 16 to
  34 % of the goals. The approach segments (gripper to the cube) are the easiest; when a goal is missed, the gripper is
  more than 4 cm off in 88 to 93 % of the tasks.
* **Seed variation**: with CEM seeds 42, 43 and 44 the rates move by a few tasks (LeWM one cube 17 / 19 / 23, fast
  LeWM 30 / 35 / 29), but which task is reached changes a lot: only 8 to 26 tasks are reached with every seed, against
  31 to 46 with at least one.
* **Near-trivial goals**: 4 (one cube) and 6 (two cubes) goals were met by the adaptive reasoning system within 5 steps;
  without them LeWM reaches 18 % and 15 %, fast LeWM 33 % and 18 %.
* **Two cubes**: on the full task the adaptive reasoning system handles two cubes much better than the world models (21 of 24
  against 0 of 24) but not better than the router alone or the continuous policy (24 of 24 each).

Limitations: the goals come from the adaptive reasoning system, not from a neutral task distribution; consecutive segments of a
run share the scene; the tolerances (4 cm for cubes and gripper, 0.2 for the opening, yaw not checked) are a choice;
planning times drift between sessions (fast LeWM 0.36 to 0.57 s per call).

## Adaptive reasoning system with the upstream CEM search (CEM 300)

The adaptive reasoning system was rerun with the upstream LeWM search (300 samples, top 30) on the 20 scenes where design v3
(900 samples, top 90) handed over; the other runs do not depend on the planner and were reused. Every model is compared
at shorter step caps (160 with one cube, 250 with two).

| System | One cube, clean | One cube, disturbed | Two cubes | All |
|---|---|---|---|---|
| Router alone | 43/43 | 14/14 | 23/24 | 80/81 |
| Adaptive reasoning system, CEM 900 / top 90 | 43/43 | 8/14 | 19/24 | 70/81 |
| Adaptive reasoning system, CEM 300 / top 30 | 43/43 | 9/14 | 22/24 | 74/81 |
| Continuous policy | 43/43 | 14/14 | 23/24 | 80/81 |
| LeWM + CEM, fast LeWM + CEM | 0/43 | 0/14 | 0/24 | 0/81 |

* On the 20 hand-over scenes: router alone 19 of 20, CEM 900 9 of 20, CEM 300 13 of 20. The smaller search did better
  here, the opposite of an earlier test in `model-adaptive-world-model` (900: 13 of 14, 300: 8 of 14, other scenes);
  with 20 and 14 scenes neither result settles it. With either search the adaptive reasoning system stays below the router
  alone and the continuous policy.
* A hand-over step costs 2.9 s with CEM 300 (about 0.9 s of router and gate, 2.0 s of CEM) instead of 6.6 s. The cost
  gap to the world models comes from the router step at every step, not from the search size.

## Continuous-policy probe

* On the replay tasks, the unchanged continuous policy (no goal image as input) passes through the recorded goal in
  77 of 89 one-cube tasks (86.5 %) and 66 of the 111 two-cube tasks of the CEM 300 replay set (59.5 %) within 50
  steps.
* On 6 evenly spaced two-cube scenes run as full episodes with a 250-step cap, it completes 5 (the sixth needs more
  steps: it succeeds in 345 steps under the 400-step cap of the main comparison).
* The continuous policy reads structured state and the target of the selected cube, while the world models read
  images and a goal image, so these are comparisons of systems with different inputs.
