"""Labels of round 5 (specification LABELS_v5.md): non-overlapping decision windows with separate reason labels.

Round 3 labelled every router-executed step with an overlapping 16-step evidence window, so one long loop produced
hundreds of nearly identical positives. Round 5 keeps the observables, the task stages, the within-stage progress table
and the progress reference of ``labels_v3.py`` (spec v3.1, imported, not copied) and changes the sampling unit:

* The router-executed part of a trajectory is cut into **segments** (maximal runs of consecutive router-executed steps;
  a setup step, a rules step, an injected step or a stand-in step ends a segment).
* Every segment is tiled with **non-overlapping windows** of ``window`` steps (12 to start with), for both classes. One
  window is one sample: the decision at its first step, labelled from the evidence inside the window only.
* **Positive, reason ``prolonged_no_progress``**: a full window without progress against the reference of its first
  step. A shorter window that ends at a stall or at the step cap without a stable completion, after at least
  ``min_terminal`` steps, is positive with reason ``no_progress_to_terminal``.
* **Positive, reason ``immediate_error:<type>``**: the executed router action has an observed harmful consequence
  within a few steps (types below). An error step always starts a window of its own, so the sample is the erroneous
  decision itself; the window before it is cut short.
* **Negative**: progress inside the window (``stage_advance`` or ``sub_progress:<what>``), or a stable completion.
* **Masked**: a window cut short without progress (by an external step, by an error step, or by the end of a rollout
  with too little evidence).

Immediate error types (all read from the stored states, never from a rule label):

* ``release_while_carrying``: the fingers are commanded open while the cube is held away from the target and the hold
  is lost within ``loss_lookahead`` steps;
* ``hold_lost_slip``: the cube is held off its support (lifted) and the hold is lost for at least two steps under a
  command that keeps the fingers shut. A hold lost while the cube still rests on the table (a lift that starts before
  the grip is firm) is a retry, not an error: only the no-progress rule can make it positive;
* ``placed_cube_lost``: two-cube scene, the handled cube falls back from cube 2 to cube 1 and stays there (the placed
  cube left the target; a one-step flicker of the placement flag during the release does not count);
* ``cube_pushed``: the resting, unheld cube moves sideways by more than ``displaced_m`` during one router step while the
  gripper is within ``push_reach_m`` of it;
* ``close_without_cube``: a close starts while the cube is not between the fingers and ends without a hold.

No error is attributed to the router within ``after_external`` steps of an injected, setup or rules step: a cube still
sliding after an injected push is the consequence of the injection.

Every positive ``prolonged_no_progress`` window also records when progress resumed under router continuation
(``steps_to_progress``; -1 = never): the **slow recoveries** (progress within ``slow_recovery_steps``) are flagged for
the audit and stay positive.

The **category** of a window is the task stage the progress reference stands at when the window starts (the stage the
task is stuck at or advancing from), mapped to the seven manipulation phases of ``CATEGORIES``.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
import labels_v3 as lv  # noqa: E402

LABEL_SPEC_VERSION = "v5.0"
CATEGORIES = ["approaching", "above_cube_positioning", "grasping", "lifting", "carrying", "placement", "releasing"]
AFTER_COMPLETION = "after_completion"   # reference stage 7 (the cube is placed and released): outside the seven phases
ERROR_TYPES = ("release_while_carrying", "hold_lost_slip", "placed_cube_lost", "cube_pushed", "close_without_cube")


@dataclass
class Params:
    """Window length and thresholds of the round 5 labels; ``progress`` holds the unchanged v3.1 progress thresholds."""
    window: int = 12                 # W: steps of one non-overlapping decision window
    min_terminal: int = 6            # a shorter no-progress window counts only at a stall or the step cap, from this length
    loss_lookahead: int = 3          # steps within which a commanded opening must lose the hold
    slip_persist: int = 2            # steps the hold must stay lost to count as a slip (the hold flag can flicker for one step)
    close_lookahead: int = 8         # steps within which a close must reach a hold
    displaced_m: float = 0.010       # sideways displacement of the resting cube during one step that counts as a push
    push_reach_m: float = 0.08       # the gripper must be within this distance of the cube for a displacement to be a push
    after_external: int = 3          # no error is attributed to the router within this many steps of an external step
    placed_persist: int = 3          # steps the handled cube must stay cube 2 before, and cube 1 after, a lost placement
    slow_recovery_steps: int = 36    # progress within this many steps of a positive window's start: a slow recovery
    error_types: tuple = ERROR_TYPES
    progress: lv.Params = field(default_factory=lv.Params)

    def record(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "progress"}
        d["error_types"] = list(self.error_types)
        return {"label_spec": LABEL_SPEC_VERSION, **d, "progress": self.progress.record()}


def source_kind(entry: dict) -> str:
    """router | setup | rules | injection | standin | settle | none for the executed action of a stored step."""
    a = entry.get("action")
    if a is not None and a["source"].startswith("setup"):
        return "setup"
    return lv.source_kind(entry)


def category_of(ref_global_stage: int) -> str:
    s = ref_global_stage % lv.STAGES_PER_CUBE
    return CATEGORIES[s] if s < len(CATEGORIES) else AFTER_COMPLETION


@dataclass
class Trace:
    """Per-step quantities of one trajectory that the windows are read from."""
    ms: list
    gs: list
    kinds: list
    ref_stage: list
    ref_m: list
    attempts: list
    losses: list
    external: list      # an injected state change was applied before the observation of this step
    since_external: list   # steps since the last step not executed by the router or the last injected state change
    last_live: int


def trace_of(run: dict, p: Params) -> Trace:
    states = run["states"]
    ms = [lv.measures(e) for e in states]
    gs = [lv.global_stage(m) for m in ms]
    kinds = [source_kind(e) for e in states]
    n = len(states)
    last_live = max(i for i, e in enumerate(states) if not e.get("settle"))
    external = [bool(e.get("injection_event")) for e in states]
    attempts, losses, a, h, prev = [], [], 0, 0, None
    for i in range(n):
        f = states[i]["router"]["fingers"]
        if f == "closing" and prev not in ("closing", "holding"):
            a += 1
        prev = f
        attempts.append(a)
        if i > 0 and ms[i - 1]["held"] and not ms[i]["held"] and not ms[i - 1]["at_target"]:
            h += 1
        losses.append(h)
    ref_stage, ref_m, best, rec = [], [], -1, None
    for i in range(n):
        reset = (i == 0 or kinds[i] != "router" or kinds[i - 1] != "router" or external[i]
                 or losses[i] > losses[i - 1] or attempts[i] > attempts[i - 1])
        if reset or gs[i] > best:
            best, rec = gs[i], dict(ms[i])
        elif gs[i] == best:
            rec = lv.fold_best(rec, ms[i], lv.stage_of(ms[i]))
        ref_stage.append(best)
        ref_m.append(rec)
    since, last = [], None
    for i in range(n):
        if external[i] or (i > 0 and kinds[i - 1] not in ("router", "none")):
            last = i
        since.append(10 ** 6 if last is None else i - last)
    return Trace(ms, gs, kinds, ref_stage, ref_m, attempts, losses, external, since, last_live)


def error_at(i: int, states: list, tr: Trace, p: Params) -> str | None:
    """The immediate error of the router-executed step i, or None. Only observed consequences are read."""
    if i >= tr.last_live or tr.since_external[i] < p.after_external:
        return None
    m, nxt, a = tr.ms[i], tr.ms[i + 1], states[i]["action"]["values"]
    if m["held"] and not m["at_target"]:
        if a[4] < 0:
            if any(not tr.ms[t]["held"] for t in range(i + 1, min(i + p.loss_lookahead, tr.last_live) + 1)):
                return "release_while_carrying"
        else:
            ahead = range(i + 1, min(i + p.slip_persist, tr.last_live) + 1)
            if not m["resting"] and len(ahead) == p.slip_persist and all(not tr.ms[t]["held"] and lv.stage_of(tr.ms[t]) < 6 for t in ahead):
                return "hold_lost_slip"
    if m["two_cube"] and m["cube"] == 2 and nxt["cube"] == 1:
        k = p.placed_persist
        if (i - k + 1 >= 0 and i + k <= tr.last_live and all(tr.ms[t]["cube"] == 2 for t in range(i - k + 1, i + 1))
                and all(tr.ms[t]["cube"] == 1 for t in range(i + 1, i + k + 1))):
            return "placed_cube_lost"
    if not m["held"] and not nxt["held"] and m["resting"] and m["cube"] == nxt["cube"] and not tr.external[i + 1]:
        c0, c1 = states[i]["cube"]["position_xyz"], states[i + 1]["cube"]["position_xyz"]
        near = states[i]["cube_rel_gripper"]["distance"] <= p.push_reach_m
        if near and math.hypot(c1[0] - c0[0], c1[1] - c0[1]) > p.displaced_m:
            return "cube_pushed"
    if not m["held"] and states[i]["router"]["fingers"] == "open" and a[4] > 0.5 and m["reach"] != "between":
        for t in range(i + 1, min(i + p.close_lookahead, tr.last_live) + 1):
            if tr.ms[t]["held"]:
                return None
            if tr.kinds[t] not in ("router", "none"):
                return None           # an external step took over before the close ended: not attributable
            if states[t]["router"]["fingers"] in ("open", "opening", "closed_empty"):
                return "close_without_cube"
        return "close_without_cube" if i + p.close_lookahead <= tr.last_live else None
    return None


@dataclass
class Window:
    index: int                # index of the first step in the trajectory's states
    step: int
    length: int               # router-executed steps in the window
    label: int = -1           # 0, 1, or -1 when masked
    mask: int = 0
    reason: str = ""
    reason_class: str = ""    # progress | completed | prolonged_no_progress | immediate_error | masked
    error_type: str = ""
    category: str = ""
    stage: int = 0            # the stage observed at the first step
    ref_global_stage: int = 0
    evidence_steps: int = 0
    cut_by: str = ""
    steps_to_progress: int = -1     # positives without an error: steps from the window start to the next progress
    slow_recovery: int = 0
    history_available: int = 0      # stored steps before the window start (setup and router steps), for the GRU histories

    def row(self) -> dict:
        return dict(self.__dict__)


def _progress(i: int, t: int, tr: Trace, p: Params) -> tuple[bool, str]:
    if tr.gs[t] > tr.ref_stage[i]:
        return True, "stage_advance"
    if tr.gs[t] == tr.ref_stage[i]:
        ok, what = lv.improvement(tr.ref_m[i], tr.ms[t], p.progress, stage=tr.ref_stage[i] % lv.STAGES_PER_CUBE)
        if ok:
            return True, f"sub_progress:{what}"
    return False, ""


def label_windows(run: dict, p: Params | None = None) -> tuple[list[Window], dict]:
    """The non-overlapping decision windows of one trajectory and the trajectory-level metadata."""
    p = p or Params()
    states = run["states"]
    tr = trace_of(run, p)
    summary = run["summary"]
    stable, stop = bool(summary.get("stable_success")), summary["stop_reason"]
    terminal_evidence = not stable and stop in ("stalled", "step_cap", "router_finished", "no_progress_stop")
    decided = [i for i, e in enumerate(states) if e.get("labels") and not e.get("settle") and tr.kinds[i] == "router"]
    segments, cur = [], []
    for i in decided:
        if cur and i != cur[-1] + 1:
            segments.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segments.append(cur)
    errors = {i: error_at(i, states, tr, p) for i in decided}
    errors = {i: e for i, e in errors.items() if e in p.error_types}

    windows: list[Window] = []
    for seg in segments:
        end = seg[-1]                                   # last router-executed step of the segment
        ends_rollout = end + 1 == tr.last_live          # the next stored state is the terminal entry
        s = seg[0]
        while s <= end:
            nxt_err = next((j for j in range(s + 1, min(s + p.window, end + 1)) if j in errors), None)
            stop_at = min(s + p.window, end + 1) if nxt_err is None else nxt_err     # exclusive
            w = Window(index=s, step=states[s]["step"], length=stop_at - s, stage=lv.stage_of(tr.ms[s]), ref_global_stage=tr.ref_stage[s],
                       category=category_of(tr.ref_stage[s]), history_available=s)
            w.cut_by = "error" if nxt_err is not None else ("window" if w.length == p.window else ("end_of_rollout" if ends_rollout else "external"))
            if s in errors:
                w.label, w.reason_class, w.error_type = 1, "immediate_error", errors[s]
                w.reason, w.evidence_steps = f"immediate_error:{errors[s]}", 1
            else:
                found = next(((t, what) for t in range(s + 1, stop_at + 1) for ok, what in [_progress(s, t, tr, p)] if ok), None)
                if found:
                    w.label, w.reason_class, w.reason, w.evidence_steps = 0, "progress", found[1], found[0] - s
                elif w.cut_by == "end_of_rollout" and stop == "finished" and stable:
                    w.label, w.reason_class, w.reason, w.evidence_steps = 0, "completed", "completed", w.length
                elif w.length == p.window:
                    w.label, w.reason_class, w.reason, w.evidence_steps = 1, "prolonged_no_progress", "prolonged_no_progress", w.length
                elif w.cut_by == "end_of_rollout" and terminal_evidence and w.length >= p.min_terminal:
                    w.label, w.reason_class, w.reason, w.evidence_steps = 1, "prolonged_no_progress", f"no_progress_to_terminal:{stop}", w.length
                else:
                    w.mask, w.reason_class, w.reason, w.evidence_steps = 1, "masked", f"short_window:{w.cut_by}", w.length
                if w.label == 1:                        # when does progress resume under router continuation?
                    t = stop_at + 1
                    while t <= tr.last_live and tr.kinds[t - 1] == "router":
                        if _progress(s, t, tr, p)[0]:
                            w.steps_to_progress = t - s
                            w.slow_recovery = int(t - s <= p.slow_recovery_steps)
                            break
                        t += 1
            windows.append(w)
            s = stop_at
    pos = [w for w in windows if w.label == 1]
    meta = {"stop_reason": stop, "stable_success": stable, "driver": run.get("driver"), "label_params": p.record(),
            "n_segments": len(segments), "n_router_steps": len(decided), "n_windows": len(windows),
            "n_positive": len(pos), "n_negative": sum(w.label == 0 for w in windows), "n_masked": sum(w.mask for w in windows),
            "n_immediate_error": sum(w.reason_class == "immediate_error" for w in windows),
            "n_prolonged": sum(w.reason_class == "prolonged_no_progress" for w in windows),
            "n_slow_recovery": sum(w.slow_recovery for w in windows),
            "problem_categories": sorted({w.category for w in pos}),
            "error_types": sorted({w.error_type for w in pos if w.error_type}),
            "hold_losses": tr.losses[tr.last_live], "grasp_attempts": tr.attempts[tr.last_live]}
    return windows, meta
