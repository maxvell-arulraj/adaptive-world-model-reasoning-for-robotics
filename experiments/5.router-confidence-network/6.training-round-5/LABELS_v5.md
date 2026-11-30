# Labelling specification v5.0 (round 5)

Implementation: [labels_v5.py](labels_v5.py). Built on [specification v3.1](../4.training-round-3/LABELS_v3.md): the
observables, the task stages 0 to 7 per cube, the within-stage progress table, its thresholds and the progress
reference (best stage and best measures since the last reset) are imported unchanged. v5.0 changes the sampling unit,
the horizon and the reasons. The target stays an **intervention proxy**: no planner comparison has shown yet that
intervening at the positive windows helps.

## Segments and windows

* A **segment** is a maximal run of consecutive live steps executed by the router. A setup step, a rules step, an
  injected step or a stand-in step ends it. The progress reference is reset at the first step of every segment and at
  every injected state change, in addition to the v3.1 resets (hold loss, start of a grasp attempt).
* Each segment is tiled from its first step with **non-overlapping windows** of W = 12 steps. A window is one sample
  for both classes: the input is the decision at its first step (and, for the GRU, the stored steps before it); the
  label comes from the observations inside the window.
* An **immediate error** at a step inside a window cuts that window just before the step; the error step starts the
  next window.

## Label of a window, in order

| Order | Condition | Label | Reason |
|---|---|---|---|
| 1 | the first step is an immediate error | 1 | `immediate_error:<type>` |
| 2 | an observation of the window is above the reference stage, or improves on the reference measures in that stage | 0 | `stage_advance`, `sub_progress:<what>` |
| 3 | the window reaches the end of a rollout that finished with a stable completion | 0 | `completed` |
| 4 | W steps without 2 or 3 | 1 | `prolonged_no_progress` |
| 5 | the window ends with the rollout at a stall, the step cap, the early stop of the generator (48 router steps without progress) or the router's "finished", no stable completion, at least 6 steps | 1 | `no_progress_to_terminal:<stop>` |
| 6 | anything else (cut by an external step, by an error step or by the end with too little evidence) | masked | `short_window:<cut>` |

`reason_class` groups the reasons into `immediate_error`, `prolonged_no_progress`, `progress`, `completed`, `masked`.

## Immediate errors

Read from the stored states of the steps after the action; no rule label, no expected move.

| Type | Definition |
|---|---|
| `release_while_carrying` | the executed action opens the fingers while the cube is held away from the target, and the hold is lost within 3 steps |
| `hold_lost_slip` | the cube is held off its support (lifted) away from the target, the executed action keeps the fingers shut, and the hold is lost for the next 2 steps (a one-step flicker of the hold flag does not count). A hold lost while the cube still rests on the table, as in a lift that starts before the grip is firm, is a retry and not an error |
| `placed_cube_lost` | two-cube scene: the handled cube was cube 2 for 3 steps and is cube 1 for the next 3 (the placed cube left the target) |
| `cube_pushed` | the unheld, resting cube moves sideways by more than 1 cm during the step while the gripper is within 8 cm of it, and no injected state change explains it |
| `close_without_cube` | a close starts with open fingers while the cube is not between them (1 cm on every axis) and no hold follows within 8 steps |

No error is attributed to the router within 3 steps of an external step.

## Slow recoveries

Every positive window without an error records `steps_to_progress`: the number of steps from its first step to the
first later observation that shows progress against the window's reference, under uninterrupted router continuation
(-1 when progress never resumes). `slow_recovery` = 1 when that number is at most 36. Slow recoveries stay positive;
the flag exists so that the audit can list them and the evaluation can be repeated without them.

## Category

The category of a window is the stage of its progress reference at the first step, taken per cube: approaching
(stage 0), above-cube positioning (1), grasping (2), lifting (3), carrying (4), placement (5), releasing (6). A window
whose reference is stage 7 (cube placed and released) is `after_completion`, outside the seven categories. A
trajectory is **problem-containing in a category** when at least one of its windows is positive in that category.

## History fields

`history_available` is the number of stored steps before the window's first step (setup and router steps). A window
with at least 8 or 16 preceding steps has an intact GRU history of that length; shorter histories are padded as in
round 4 and counted in the dataset summary.

## Parameters

| Parameter | Value | Note |
|---|---|---|
| window W | 12 | starting value; round 3 used an overlapping horizon of 16 |
| terminal minimum | 6 | half a window |
| loss look-ahead | 3 | as in v3.1 |
| slip persistence | 2 | chosen on the development rollouts: the hold flag flickers for single steps |
| close look-ahead | 8 | a close takes 4 to 6 steps |
| push displacement / reach | 1 cm / 8 cm | |
| steps without attribution after an external step | 3 | chosen on the development rollouts: 10 of 20 pushes were consequences of an injected push |
| lost-placement persistence | 3 | chosen on the development rollouts: none of the 5 first detections persisted (flicker of the placement flag during the release) |
| slow-recovery bound | 36 | three windows |
| progress thresholds, reference | as v3.1 | unchanged |
