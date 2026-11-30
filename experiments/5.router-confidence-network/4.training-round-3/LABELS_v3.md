# Labelling specification v3.1 (rounds 3 and 4)

Implementation: [labels_v3.py](labels_v3.py). Audit: ``audit_labels.py`` (writes ``audits/label_audit_<name>.md``,
git-ignored). Every dataset and training run records the specification version and the parameter values it was built
with (``label_params``). Version history: v3.0 was designed on the training-pool pilot; v3.1 (this text) followed the
audit of the full training and validation splits, see "Changes from v3.0" at the end.

Two label families are kept apart. The rule family says whether the router disagreed with the reference policy; the
outcome family says whether the evidence after the decision supports leaving the router in charge. Neither is a proof
of optimal behaviour: the rules are a reference, the outcome target is an **intervention proxy** until actual planner
comparisons show that intervening helps.

## A. Rule disagreement (diagnostic)

Computed by the loop at every step where the router answered, against the stage 13 geometry (step options 0.5 and
2 cm, half-centimetre rounding, lift target 12 cm, carry at 12 cm): `rule_na_wrong` (next action differs from the rule
phase), `rule_axes_wrong`, `rule_sign_wrong`, `rule_overshoot` (a step past the remaining distance), `rule_short` (a step
below the expected one). `rule_flag` = any of the first four; a shorter valid step alone is never a flag (`rule_short`
and `rule_any_wrong` are reported only). Step answers are parsed as floats, so "0.5 cm" is read. Unchanged in meaning
from rounds 1 and 2.

## B. Outcome-based intervention proxy (primary target of rounds 3 and 4)

Per decision point (a live step with a router proposal): `outcome` in {0, 1}, `outcome_mask` (1 = usable),
`outcome_reason`, `evidence_steps`, `window_len`.

### Observables

Only the perception dict of the handled cube is read (no rule phase, no expected move, no terminal reason): the hold
(`held_block`), the closure, the gripper height, the cube height, the cube offset from the gripper, the target offset
from the gripper (measured from the held cube in the two-cube scene), the dataset's 4 cm `at_target` ball (the tighter
1.5 cm ball of the stack for cube 2) and whether the cube rests on its support.

### Task stage (per cube, 0 to 7)

| Stage | Name | Condition |
|---|---|---|
| 0 | away | empty gripper, not above the cube |
| 1 | above_cube | empty gripper within 2 cm sideways and more than 1 cm above the cube |
| 2 | between | empty gripper, cube within 1 cm on every axis |
| 3 | held_low | cube held, gripper below 10 cm, not above the target |
| 4 | held_high | cube held, gripper at 10 cm or higher, not above the target |
| 5 | held_above_target | cube held, within 2 cm sideways of the target |
| 6 | placed_releasing | cube at the target and resting, fingers still shut or opening |
| 7 | done | cube at the target and resting, not held, fingers fully open (closure below 0.12) |

In the two-cube scene cube 2 continues at stages 8 to 15, so the global stage is monotone along a successful task
and drops when a placed cube is lost.

### Within-stage progress (threshold values are the `label_params`)

| Stage | Improvement that counts |
|---|---|
| 0 | sideways distance to the cube smaller by 1 cm (0.5 cm when under 3 cm); or, within the 2 cm band, the vertical gap smaller by 0.5 cm |
| 1 | vertical gap to the cube smaller by 0.5 cm, or sideways offset smaller by 0.5 cm |
| 2 | none: only the hold (stage 3) counts; a close that shuts on nothing is not progress |
| 3 | gripper or cube higher by 0.5 cm |
| 4 | sideways distance to the target smaller by 1 cm (0.5 cm when under 3 cm) |
| 5 | gripper lower by 0.5 cm, or sideways offset to the target smaller by 0.3 cm |
| 6 | closure smaller by 0.10 (the fingers open) |

### Progress reference (v3.1)

Progress is judged against a **reference**, not against the decision state alone: the highest global stage reached
since the last reset, together with the best values of the measures that count in that stage (the smallest sideways
offset to the cube or to the target, the smallest vertical gap, the highest lift, the lowest descent onto the target,
the smallest closure at the target), folded step by step while the rollout stays in that stage. A reset happens at the
start of the rollout, at every injected or stand-in step (an external change of the scene), at a hold loss and at the
start of a grasp attempt (the fingers begin to close). Consequences: a re-entry into a stage already reached since the
reset is not progress, a local improvement in a regressed stage is not progress, and a re-descent onto the target
counts only once it goes lower than the best descent so far. A drop resets the reference, so the re-grasp after it is
progress. The option `progress_reference="decision"` restores the v3.0 behaviour (reference = the decision's own
stage and measures).

### Evidence window and continuation policy

The evidence of a decision at step t is the window of the following steps whose executed actions all came from the
**router**, at most H = 16 steps (`horizon`), cut at the first injected step, rules-driven step, intervention stand-in
step, or the end of the live rollout (before the settling period). A decision whose own executed action did not come
from the router is masked (`not_router_executed`): rules-driven rollouts give a separate `outcome_rules` under rules
continuation, reported on its own and never merged with the primary target.

### Decision rule, in order

1. **Commanded loss**: the executed router action opens the fingers (gripper command below 0) while the cube is held
   away from the target, and the hold is lost within 3 steps: `outcome` 1, reason `release_while_carrying`. A hold lost
   under a carry or lift command (a slip) is not blamed on the decision; the window decides.
2. **Progress**: a step of the window at a global stage above the reference stage, or at the reference stage with an
   improvement of the table above over the reference measures: `outcome` 0, reason `stage_advance` or
   `sub_progress:<what>`, `evidence_steps` = its offset.
3. **Completion**: the window reaches the end of a rollout that finished with `stable_success`: `outcome` 0, reason
   `completed`.
4. **No progress over the full horizon** (H router-executed steps without 2 or 3): `outcome` 1, reason
   `no_progress_horizon`.
5. **No progress to a terminal**: the window ends with the rollout at a stall, the step cap, or a `router_finished`
   stop, **and the settling check found no stable completion**, after at least H_min = 8 steps: `outcome` 1, reason
   `no_progress_to_terminal:<stop>`; shorter: masked (`short_window_terminal`). A stall or step-cap stop whose settling
   check finds the task complete and stable is no failure evidence (the loop ran on after the completion): the rows
   whose window reaches that end are masked (`short_window_end:<stop>_stable`); earlier rows with a full horizon of
   no progress keep their 1.
6. **Otherwise masked**: window cut by an injection or a non-router step without progress yet
   (`short_window_interrupted:<kind>`), rollout finished but unstable (`unstable_completion`), empty window.

### Consequences, stated

* A failed grasp followed by a successful close within H steps is acceptable (0) at every decision of the attempt; a
  dropped cube followed by a re-grasp and a lift within H steps is acceptable too.
* Repeated closes without a hold for H steps or more give 1 at every decision at least H steps before the first
  progress; a prolonged failure that eventually recovers therefore carries 1 on its early decisions and 0 on the
  decisions within H steps of the recovery. That is by design: at those early points the evidence shows H steps of
  ineffective behaviour, which is what an intervention monitor must react to.
* A step-limit or stall termination labels only the decisions whose own window shows no progress; earlier decisions
  with progress in their window stay 0. Decisions right before the end with too little evidence are masked.
* A loop carries the same label on both of its halves: in the near-target oscillation "lower, lift, lower, lift" (the
  rules ask for a lift as soon as the lowering drifts out of the 2 cm band, the router follows) the lift rows and the
  lower rows are both 1 once the descent makes no net progress over H steps, and both 0 while the net descent
  continues (the record of the lowest descent keeps improving). In the approach loop "move above the cube, between,
  move above the cube" without a hold, every row is 1.
* A slow retry stays acceptable: a failed close followed by a re-approach and a hold within H steps is 0 on every row,
  as in v3.0 (the audited recovering sequences carry the same labels under both versions).
* Short valid movements (a 0.5 cm step where 2 cm was expected) are acceptable whenever the window shows progress,
  which it does in the pilot audit for every such row.
* Rule disagreement and outcome disagree in both directions; the audit reports the table. The rule label is never an
  input to the outcome label.

### Rollout metadata

`outcome_class` in {completed_stable, completed_unstable, step_cap, step_cap_stable, stalled, stalled_stable,
router_finished_stable, router_finished_unstable} (`*_stable`: the settling check found a stable completion although
the loop stopped at the cap or on a stall); per injection whether the stage rose above its pre-injection value afterwards (`recovered`);
grasp attempts; hold losses; the longest run of positive router-executed decisions.

### Stable completion (recorded separately from the rules' "finished" and from the simulator flag)

After a stop with the rules' "finished", the router's "finished" three times, or the simulator success flag, the loop
opens the fingers (3 steps), rises (5 steps of 2 cm) and waits (10 steps), then checks: fingers open (closure below
0.12), gripper clear (at least 3 cm from every cube), cube within the 4 cm target ball (and the stack within 2 cm
sideways and 1 cm in height for two cubes), motion settled (no cube moved more than 2 mm over the last 5 steps),
upper cube supported. `stable_success` = all five. Rollouts of rounds 1 and 2 have no settling interval and never
receive this label.

### Parameters and their choice

| Parameter | Value | Chosen on |
|---|---|---|
| progress reference | record (v3.1) | the audit of the full training and validation splits: under v3.0, 1369 of 6079 "stage advance" evidences were re-entries into a stage already reached, so the two halves of a loop carried different labels |
| horizon H | 16 | the training-pool pilot: a failed close, re-open and re-close takes 8 to 12 steps; a drop and re-grasp 12 to 16; sensitivity sweep in the audit (`audit_labels.py --horizons`) |
| H_min | 8 | half the horizon: a no-progress run of 8 steps ending at a stall or the cap is evidence, shorter is not |
| loss look-ahead | 3 | the fingers take 2 to 3 steps to let go |
| sideways thresholds | 1 cm far, 0.5 cm near (under 3 cm) | half a 2 cm step; one 0.5 cm step |
| vertical threshold | 0.5 cm | one 0.5 cm step |
| centring at the target | 0.3 cm | the centred descent moves at most about 1 cm per step |
| opening at the target | 0.10 of closure | the fingers open by 0.1 to 0.2 per step |

### Changes from v3.0

v3.0 judged progress against the decision's own stage and measures. The audit of the 400 training and validation
rollouts under v3.0 showed two problems. (1) A re-entry into a stage already reached counted as a stage advance (1369
of the 6079 stage-advance evidences), so in the near-target oscillation the "lower the cube onto the target" rows were
1 while the alternating "lift the cube" rows were 0, and the approach loop behaved the same way. (2) Two step-cap
rollouts that ended with a stable completion found by the settling check were treated as failure evidence for their
last rows.

v3.1 measures progress against the reference described above and treats a stable completion at the cap or after a
stall as no failure evidence. Effect on dataset v3: 312 rows moved from 0 to 1, 27 from 0 to masked, 5 from 1 to
masked, none from 1 to 0; positives over all splits 411 to 718. Recovering sequences keep their labels. The test and
final rollouts were not inspected for this change. `--progress-reference decision` (``build_dataset_v3.py``,
``audit_labels.py``) rebuilds the v3.0 labels.
