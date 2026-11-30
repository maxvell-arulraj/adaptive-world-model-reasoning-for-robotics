"""Labels of round 3 (specification LABELS_v3.md): rule disagreement, task stage, progress and the intervention proxy.

Two label families are computed for every decision point (a step where the router answered) of a rollout JSON
written by ``rollout_loop.py``:

A. **Rule disagreement** (``rule_*``): the diagnostic labels of rounds 1 and 2, already stored per step by the loop
   (``confidence_net.labels_from_score`` on the stage 13 geometry): ``rule_flag`` = next action wrong, axes wrong, sign
   wrong or overshoot; ``rule_short`` (a shorter valid step) stays out of the flag. The rules are a reference policy,
   not a proof of optimal behaviour.

B. **Outcome-based intervention proxy** (``outcome``, ``outcome_mask``, ``outcome_reason``): does the evidence after the
   decision, under router continuation, show acceptable progress or recovery (0), persistent ineffective behaviour or a
   defined failure (1), or nothing trustworthy (masked)? The evidence is the window of the next ``H`` steps whose
   executed actions all came from the router, cut at the first injection, rules-driven step, intervention stand-in or
   end of the rollout. Progress is task-stage aware: a higher stage, or a within-stage improvement above a threshold
   (closer to the cube sideways, lower onto it, higher with it, closer to the target with it, lower onto the target,
   fingers opening at the target). A loss event commanded by the router (opening the fingers while carrying the cube
   away from the target) is a failure at that decision. A slip during a carry or a close that caught nothing is not
   blamed on the decision: the window decides, and a retry that recovers within ``H`` steps is acceptable.

Progress is measured against a **reference** (spec v3.1): the best global stage reached since the last reset, and the
best measures within that stage (the lowest gripper above the target, the highest lift, the smallest sideways offset,
...). A reset happens at the start of the rollout, at an injected or stand-in step, at a hold loss and at the start of a
grasp attempt. A re-entry into a stage already reached since the reset is therefore not progress, and a local
improvement in a regressed stage is not either: the oscillation "lift, lower, lift, lower" of a near-target loop and
the "approach, between, approach" loop of a failed grasp carry the same label on both halves of the loop. The
``progress_reference="decision"`` option reproduces spec v3.0 (progress relative to the decision state alone).

The same stage and progress quantities give the per-step causal summaries used by the simple progress monitor and the
hand-designed history baseline (steps since the last progress event, grasp attempts so far, steps in the stage).

Nothing here reads a rule label, an expected move or a terminal reason to decide the outcome target; the rollout's stop
reason only tells whether a short window at the end of a rollout is evidence (stall, step cap) or not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

LABEL_SPEC_VERSION = "v3.1"
CLOSURE_OPEN = 0.12          # fingers fully open below this (test 8 threshold)
HIGH_M = 0.10                # "high" from here (perception threshold gripper_height_low)
ABOVE_XY_M = 0.02            # sideways band of "above" (perception rel_above_xy)
CLOSE_TOLERANCE_M = 0.01     # "between the fingers": within this on every axis (test 8)
AT_TARGET_M = 0.04           # cube at the target: the dataset's success ball
STAGES = ["away", "above_cube", "between", "held_low", "held_high", "held_above_target", "placed_releasing", "done"]
STAGES_PER_CUBE = len(STAGES)
ROUTER_SOURCES = ("router",)


@dataclass
class Params:
    """Horizon and thresholds of the outcome target; the defaults are the values chosen on the training-pool pilot."""
    horizon: int = 16            # H: steps of router-executed evidence after the decision
    min_terminal: int = 8        # H_min: a shorter no-progress window counts only when it ends at a stall or the step cap
    loss_lookahead: int = 3      # steps within which a commanded opening must lose the hold to count as a loss
    xy_far_m: float = 0.010      # sideways improvement that counts, far from the object (more than xy_near_m away)
    xy_near_m: float = 0.005     # sideways improvement that counts, within 3 cm of the object
    z_m: float = 0.005           # vertical improvement that counts (descent onto the cube or the target, lift)
    centre_m: float = 0.003      # sideways centring that counts while above the target
    closure_open_step: float = 0.10   # opening that counts at the target
    event_xy_m: float = 0.003    # per-step improvement that counts as a causal progress event (history summaries)
    event_z_m: float = 0.003
    progress_reference: str = "record"   # "record": best stage and measures since the last reset (v3.1); "decision": v3.0

    def record(self) -> dict:
        return {"label_spec": LABEL_SPEC_VERSION, **self.__dict__}


# ---------------------------------------------------------------------------------------------
# Observable quantities of one stored step
# ---------------------------------------------------------------------------------------------
def measures(entry: dict) -> dict:
    """Numbers the stage and the progress are read from: the perception dict of the handled cube, no rule word."""
    g = entry["gripper"]
    crg, trg, trc = entry["cube_rel_gripper"], entry["target_rel_gripper"], entry["target_rel_cube"]
    held = g.get("held_block") is not None
    two = "current_cube" in entry
    k = entry.get("current_cube", 1)
    if two:
        place = entry.get("placement") or {}
        resting = place.get("resting_1" if k == 1 else "resting_2", entry["cube"]["state"] == "on_table")
    else:
        resting = entry["cube"]["state"] == "on_table"
    dx, dy, dz = crg["delta_xyz"]
    reach = "between" if max(abs(dx), abs(dy), abs(dz)) <= CLOSE_TOLERANCE_M else (
        "above" if math.hypot(dx, dy) < ABOVE_XY_M and dz < -CLOSE_TOLERANCE_M else "away")
    return {"held": held, "closure": float(g["closure"]), "gz": float(g["position_xyz"][2]), "cube_z": float(entry["cube"]["position_xyz"][2]),
            "dxy_cube": float(crg["distance_xy"]), "dz_cube": float(dz), "reach": reach,
            "dxy_target": float(trg["distance_xy"]), "dz_target": float(trg["delta_xyz"][2]),
            "at_target": bool(trc["at_target"]), "resting": bool(resting), "cube": k, "two_cube": two}


def stage_of(m: dict) -> int:
    """Task stage of the handled cube (0 to 7), from the measures alone."""
    if m["at_target"] and m["resting"] and not m["held"]:
        s = 7 if m["closure"] < CLOSURE_OPEN else 6
    elif m["at_target"] and m["resting"] and m["held"]:
        s = 6
    elif m["held"]:
        s = 5 if m["dxy_target"] < ABOVE_XY_M else (4 if m["gz"] >= HIGH_M else 3)
    elif m["reach"] == "between":
        s = 2
    elif m["reach"] == "above":
        s = 1
    else:
        s = 0
    return s


def global_stage(m: dict) -> int:
    """Stage over the whole task: cube 2 of a two-cube scene starts where cube 1 ended."""
    return stage_of(m) + STAGES_PER_CUBE * (m["cube"] - 1)


def improvement(m0: dict, m1: dict, p: Params, stage: int | None = None) -> tuple[bool, str]:
    """Within-stage progress from measures m0 to m1 (same stage); (True, what) when it reaches the threshold."""
    s = stage_of(m0) if stage is None else stage
    if s == 0:
        thr = p.xy_near_m if m0["dxy_cube"] < 0.03 else p.xy_far_m
        if m0["dxy_cube"] - m1["dxy_cube"] >= thr:
            return True, "closer_to_cube_xy"
        if m0["dxy_cube"] < ABOVE_XY_M and abs(m0["dz_cube"]) - abs(m1["dz_cube"]) >= p.z_m:
            return True, "closer_to_cube_z"
    elif s == 1:
        if abs(m0["dz_cube"]) - abs(m1["dz_cube"]) >= p.z_m:
            return True, "lower_onto_cube"
        if m0["dxy_cube"] - m1["dxy_cube"] >= p.xy_near_m:
            return True, "centred_on_cube"
    elif s == 3:
        if m1["gz"] - m0["gz"] >= p.z_m or m1["cube_z"] - m0["cube_z"] >= p.z_m:
            return True, "lifted"
    elif s == 4:
        thr = p.xy_near_m if m0["dxy_target"] < 0.03 else p.xy_far_m
        if m0["dxy_target"] - m1["dxy_target"] >= thr:
            return True, "closer_to_target_xy"
    elif s == 5:
        if m0["gz"] - m1["gz"] >= p.z_m:
            return True, "lower_onto_target"
        if m0["dxy_target"] - m1["dxy_target"] >= p.centre_m:
            return True, "centred_on_target"
    elif s == 6:
        if m0["closure"] - m1["closure"] >= p.closure_open_step:
            return True, "opening_at_target"
    return False, ""


def fold_best(rec: dict, m: dict, s: int) -> dict:
    """The reference measures of stage s after one more step m in that stage: the best value of every quantity that
    counts as progress in s (spec v3.1); the other fields keep the values of the first step of the stage."""
    r = dict(rec)
    if s in (0, 1):
        r["dxy_cube"] = min(r["dxy_cube"], m["dxy_cube"])
        r["dz_cube"] = min(r["dz_cube"], m["dz_cube"], key=abs)
    elif s == 3:
        r["gz"] = max(r["gz"], m["gz"])
        r["cube_z"] = max(r["cube_z"], m["cube_z"])
    elif s == 4:
        r["dxy_target"] = min(r["dxy_target"], m["dxy_target"])
    elif s == 5:
        r["gz"] = min(r["gz"], m["gz"])
        r["dxy_target"] = min(r["dxy_target"], m["dxy_target"])
    elif s == 6:
        r["closure"] = min(r["closure"], m["closure"])
    return r


def step_event(m0: dict, m1: dict, p: Params) -> bool:
    """A causal progress event between two consecutive steps (history summaries): a stage advance or a small improvement."""
    if global_stage(m1) > global_stage(m0):
        return True
    if stage_of(m0) != stage_of(m1) or m0["cube"] != m1["cube"]:
        return False
    small = Params(xy_far_m=p.event_xy_m, xy_near_m=p.event_xy_m, z_m=p.event_z_m, centre_m=p.event_xy_m, closure_open_step=0.05)
    return improvement(m0, m1, small)[0]


# ---------------------------------------------------------------------------------------------
# Per rollout
# ---------------------------------------------------------------------------------------------
def source_kind(entry: dict) -> str:
    """router | rules | injection | standin | settle for the executed action of a step (none for a terminal entry)."""
    a = entry.get("action")
    if a is None:
        return "none"
    s = a["source"]
    if s == "router":
        return "router"
    if s.startswith("injection"):
        return "injection"
    if s.startswith("settle"):
        return "settle"
    if "stand-in" in s:
        return "standin"
    return "rules"


@dataclass
class Decision:
    step: int
    index: int                      # index of the entry in the rollout's states
    stage: int
    global_stage: int
    executed_by: str
    outcome: int = -1               # 0, 1, or -1 when masked
    mask: int = 0
    reason: str = ""
    evidence_steps: int = 0         # offset of the first progress evidence, or the window length
    window_len: int = 0
    window_cut_by: str = ""
    rule: dict = field(default_factory=dict)
    causal: dict = field(default_factory=dict)
    outcome_rules: int = -1         # the same target under rules continuation (rules-driven rollouts), reported separately
    outcome_rules_reason: str = ""


def label_rollout(run: dict, p: Params | None = None, continuation: str = "router") -> tuple[list[Decision], dict]:
    """Decisions of one rollout with their labels, and the rollout-level outcome metadata."""
    p = p or Params()
    states = run["states"]
    ms = [measures(e) for e in states]
    gs = [global_stage(m) for m in ms]
    kinds = [source_kind(e) for e in states]
    n = len(states)
    summary = run["summary"]
    stable = bool(summary.get("stable_success"))
    stop = summary["stop_reason"]
    terminal_evidence = not stable and stop in ("stalled", "step_cap", "router_finished")   # a stable completion at the cap is no failure
    last_live = max(i for i, e in enumerate(states) if not e.get("settle"))   # the terminal entry before the settling steps

    # causal summaries (past only)
    events = [False] + [step_event(ms[i - 1], ms[i], p) for i in range(1, n)]
    last_event, since = -1, []
    attempts, prev_fingers, attempts_so_far = 0, None, []
    stage_start, in_stage = 0, []
    hold_losses, losses_so_far = 0, []
    for i in range(n):
        if events[i]:
            last_event = i
        since.append(i - last_event if last_event >= 0 else i + 1)
        f = states[i]["router"]["fingers"]
        if f == "closing" and prev_fingers not in ("closing", "holding"):
            attempts += 1
        prev_fingers = f
        attempts_so_far.append(attempts)
        if i > 0 and gs[i] != gs[i - 1]:
            stage_start = i
        in_stage.append(i - stage_start)
        if i > 0 and ms[i - 1]["held"] and not ms[i]["held"] and not ms[i - 1]["at_target"]:
            hold_losses += 1
        losses_so_far.append(hold_losses)

    # progress reference (spec v3.1): the best stage since the last reset, and the best measures within that stage
    ref_stage, ref_m = [], []
    best, rec = -1, None
    for i in range(n):
        reset = i == 0 or kinds[i] in ("injection", "standin") or losses_so_far[i] > losses_so_far[i - 1] or attempts_so_far[i] > attempts_so_far[i - 1]
        if reset or p.progress_reference == "decision" or gs[i] > best:
            best, rec = gs[i], dict(ms[i])
        elif gs[i] == best:
            rec = fold_best(rec, ms[i], stage_of(ms[i]))
        ref_stage.append(best)
        ref_m.append(rec)

    decisions: list[Decision] = []
    for i, e in enumerate(states):
        if not e.get("labels") or e.get("settle"):
            continue
        d = Decision(step=e["step"], index=i, stage=stage_of(ms[i]), global_stage=gs[i], executed_by=kinds[i])
        lab = e["labels"]
        d.rule = {"rule_flag": lab["flag"], "rule_na_wrong": lab["na_wrong"], "rule_axes_wrong": lab["axes_wrong"], "rule_sign_wrong": lab["sign_wrong"],
                  "rule_overshoot": lab["overshoot"], "rule_short": lab["short"], "rule_any_wrong": lab["any_wrong"]}
        d.causal = {"steps_since_progress": since[i], "grasp_attempts_so_far": attempts_so_far[i], "steps_in_stage": in_stage[i],
                    "hold_losses_so_far": losses_so_far[i], "stage": d.stage, "global_stage": d.global_stage, "step_index": i}
        _outcome(d, i, states, ms, gs, kinds, p, "router", last_live, terminal_evidence, stable, stop, ref_stage[i], ref_m[i])
        if run.get("driver") == "rules" or kinds[i] == "rules":
            r = Decision(step=e["step"], index=i, stage=d.stage, global_stage=d.global_stage, executed_by=kinds[i])
            _outcome(r, i, states, ms, gs, kinds, p, "rules", last_live, terminal_evidence, stable, stop, ref_stage[i], ref_m[i])
            d.outcome_rules, d.outcome_rules_reason = (r.outcome if not r.mask else -1), r.reason
        decisions.append(d)

    # rollout-level metadata
    inj = summary.get("injections_actual", [])
    recovered = []
    for rec in inj:
        i0 = next((i for i, e in enumerate(states) if e["step"] == rec["step"]), None)
        if i0 is None:
            continue
        before = gs[max(0, i0 - 1)]
        after = max(gs[i0:last_live + 1]) if i0 <= last_live else before
        recovered.append({"name": rec["name"], "step": rec["step"], "stage_before": before, "max_stage_after": after, "recovered": after > before})
    runs_no_progress = _longest_no_progress(decisions)
    if stop == "finished" and stable:
        outcome_class = "completed_stable"
    elif stop == "finished":
        outcome_class = "completed_unstable"
    elif stop == "router_finished":
        outcome_class = "router_finished_stable" if stable else "router_finished_unstable"
    else:
        outcome_class = f"{stop}_stable" if stable else stop      # a stable completion found at the cap or after a stall
    meta = {"outcome_class": outcome_class, "stop_reason": stop, "stable_success": stable, "driver": run.get("driver"),
            "max_global_stage": max(gs[: last_live + 1]), "hold_losses": hold_losses, "grasp_attempts": attempts,
            "injections": recovered, "longest_no_progress_router_run": runs_no_progress, "label_params": p.record(),
            "n_decisions": len(decisions), "n_router_executed": sum(d.executed_by == "router" for d in decisions),
            "n_positive": sum(d.outcome == 1 for d in decisions), "n_negative": sum(d.outcome == 0 for d in decisions),
            "n_masked": sum(d.mask == 1 for d in decisions)}
    return decisions, meta


def _outcome(d: Decision, i: int, states, ms, gs, kinds, p: Params, policy: str, last_live: int, terminal_evidence: bool, stable: bool, stop: str,
             ref_stage: int, ref_m: dict) -> None:
    """The outcome target of decision i under one continuation policy (router or rules); ``ref_stage`` and ``ref_m`` are
    the progress reference of the decision (its own stage and measures under ``progress_reference="decision"``)."""
    wanted = ("router",) if policy == "router" else ("rules",)
    if kinds[i] not in wanted:
        d.mask, d.reason = 1, f"not_{policy}_executed:{kinds[i]}"
        return
    # the evidence window: following steps executed by the same policy, at most H, within the live part of the rollout
    j, cut = i + 1, "horizon"
    while j <= last_live and (j - i) <= p.horizon:
        k = kinds[j]
        if j == last_live:        # the terminal entry has no executed action: it is the last observation of the window
            j += 1
            cut = "end_of_rollout"
            break
        if k not in wanted:
            cut = f"interrupted:{k}"
            break
        j += 1
    window = list(range(i + 1, min(j, last_live + 1)))
    d.window_len, d.window_cut_by = len(window), cut
    if not window:
        d.mask, d.reason = 1, f"empty_window:{cut}"
        return
    # a loss commanded by the policy: fingers opened while carrying the cube away from the target
    a = states[i]["action"]["values"]
    if ms[i]["held"] and not ms[i]["at_target"] and a[4] < 0:
        for t in window[: p.loss_lookahead]:
            if not ms[t]["held"]:
                d.outcome, d.reason, d.evidence_steps = 1, "release_while_carrying", t - i
                return
    # progress: a stage above the reference, or an improvement on the reference measures within the reference stage,
    # or the completion of the task
    for t in window:
        if gs[t] > ref_stage:
            d.outcome, d.reason, d.evidence_steps = 0, "stage_advance", t - i
            return
        if gs[t] == ref_stage:
            ok, what = improvement(ref_m, ms[t], p, stage=ref_stage % STAGES_PER_CUBE)
            if ok:
                d.outcome, d.reason, d.evidence_steps = 0, f"sub_progress:{what}", t - i
                return
    if cut == "end_of_rollout" and stop == "finished" and stable:
        d.outcome, d.reason, d.evidence_steps = 0, "completed", len(window)
        return
    # no progress seen
    d.evidence_steps = len(window)
    if len(window) >= p.horizon:
        d.outcome, d.reason = 1, "no_progress_horizon"
    elif cut == "end_of_rollout":
        if stop == "finished" and not stable:
            d.mask, d.reason = 1, "unstable_completion"
        elif terminal_evidence and len(window) >= p.min_terminal:
            d.outcome, d.reason = 1, f"no_progress_to_terminal:{stop}"
        elif terminal_evidence:
            d.mask, d.reason = 1, f"short_window_terminal:{stop}"
        else:
            d.mask, d.reason = 1, f"short_window_end:{stop}" + ("_stable" if stable and stop != "finished" else "")
    else:
        d.mask, d.reason = 1, f"short_window_{cut}"


def _longest_no_progress(decisions: list[Decision]) -> int:
    best, run = 0, 0
    for d in decisions:
        if d.outcome == 1:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def decision_rows(decisions: list[Decision]) -> list[dict]:
    return [{"step": d.step, "index": d.index, "stage": d.stage, "global_stage": d.global_stage, "executed_by": d.executed_by,
             "outcome": d.outcome, "outcome_mask": d.mask, "outcome_reason": d.reason, "evidence_steps": d.evidence_steps,
             "window_len": d.window_len, "window_cut_by": d.window_cut_by, "outcome_rules": d.outcome_rules,
             "outcome_rules_reason": d.outcome_rules_reason, **d.rule, **d.causal} for d in decisions]
