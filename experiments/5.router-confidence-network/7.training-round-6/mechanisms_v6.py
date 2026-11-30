"""Observed mechanisms of round 6: repeated unsuccessful grasping and lift-lower placement loops.

Both mechanisms are read from the stored states of a trajectory (gripper height, finger state, hold flag, cube and
target offsets), never from the task-stage category of a window or from the name of the family or disturbance that
produced the trajectory. The decision windows and their labels are those of specification v5.0 (``labels_v5``),
unchanged; this module only says which windows belong to which mechanism and in which role.

**Grasp attempts and retry chains.** An attempt starts where the fingers enter ``closing`` from an open or empty state
(the attempt counter of ``labels_v5.trace_of``) and lasts until the next attempt starts. It is **successful** when the
handled cube is held at stage 4 or above (lifted to the carry height, above the target, or placed). Its failure is
observed at the first step without success where the fingers report ``closed_empty``, ``opening`` or ``open``, or where
the hold is lost. A **retry chain** is a run of consecutive attempts on the same cube in which every attempt but the
last failed; the chains with two or more attempts are the instances of ``grasp_retry``. A chain is **recovered** when
its last attempt succeeds. Its span runs from the start of the first attempt to the first successful step (recovered)
or to the end of the last attempt.

**Placement episodes and lift-lower cycles.** A placement episode starts at the first held step at stage 5 (the cube
within 2 cm of the target sideways) and lasts while the cube stays held. The gripper height inside the episode is read
with a hysteresis of ``hysteresis_m``: a **lift event** is a rise of at least that much after a descent of at least
that much. An episode with ``loop_min_lifts`` or more lift events is an instance of ``placement_loop``; its span runs
from the low point before the first lift to the end of the episode. Episodes with fewer lift events are the comparable
placements.

**Roles of a window** (the window's own v5.0 label decides between problematic and acceptable):

* ``grasp_retry``: a window that starts inside a chain span. Positive: ``problematic``. Negative in a recovered chain
  whose successful grasp follows within ``recovery_steps`` of the window start: ``acceptable`` (a grasp retry that
  recovers). Negative otherwise: ``ambiguous`` (the progress reference of v5.0 restarts at every attempt and every
  hold loss, so each re-close of a failing chain can read as a stage advance).
* ``placement_loop``: a window that starts inside a loop span. Positive: ``problematic``. Negative with genuine
  progress: ``acceptable``. Negative without genuine progress: ``ambiguous`` (a marginal new low or centring step inside
  the loop that the progress rule accepts).
* ``placement_progress``: a window that starts inside a placement episode outside any loop span and is negative with
  genuine progress: ``acceptable`` (a placement that makes genuine progress). Such a window without genuine progress is
  ``ambiguous``; a positive one belongs to neither mechanism (``other``).

**Genuine progress** of a negative placement window, read on the v5.0 evidence steps (the window and the step after
it): the stage advances beyond the window's reference stage (placed, released, next cube); or the window is a stable
completion; or the gripper reaches a new low at least ``genuine_descent_m`` below every earlier height of the episode
(the stage-independent descent: inside a loop the progress rule of v5.0 reads only the steps inside the 2 cm band,
which sit at the top of each cycle); or the window shows progress and holds no lift event.

A window that starts inside both a chain span and a placement episode (rare: a regrasp near the target) is given to the
grasp-retry mechanism. Masked windows of v5.0 keep their mechanism and get the role ``masked``.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "6.training-round-5"))
import labels_v5 as l5  # noqa: E402

lv = l5.lv
MECHANISM_SPEC_VERSION = "v6.0"
MECHANISMS = ("grasp_retry", "placement_loop")
ROLES = ("problematic", "acceptable", "ambiguous", "other", "masked")
SUCCESS_STAGE = 4            # held at the carry height or beyond: the grasp held


@dataclass
class Params:
    hysteresis_m: float = 0.005     # rise and descent that count as a direction change of the gripper height
    loop_min_lifts: int = 2         # lift events in one placement episode that make a loop
    min_chain_attempts: int = 2     # attempts of one chain that make a retry
    genuine_descent_m: float = 0.010   # new low of the gripper below every earlier height of the episode that counts as genuine
    recovery_steps: int = 36        # a negative retry window is acceptable when the chain's successful grasp follows within this
                                    # many steps of the window start (the slow-recovery horizon of v5.0)

    def record(self) -> dict:
        return {"mechanism_spec": MECHANISM_SPEC_VERSION, **asdict(self)}


@dataclass
class Attempt:
    cube: int
    start: int                  # index of the first ``closing`` step
    end: int                    # last index of the attempt (the step before the next attempt, or the last live step)
    started_by: str             # source kind of the step before the close: router, setup, injection, rules
    success_at: int = -1        # first index held at stage >= SUCCESS_STAGE
    failed_at: int = -1         # first index where the failure is observed
    failure: str = ""           # closed_empty | hold_lost_on_support | hold_lost_lifted | reopened | unresolved

    @property
    def success(self) -> bool:
        return self.success_at >= 0


@dataclass
class Chain:
    cube: int
    attempts: list
    recovered: bool
    span: tuple                 # (first index, last index) inclusive
    onset: int                  # index where the first failure is observed
    router_attempts: int
    failures: list = field(default_factory=list)


@dataclass
class Episode:
    cube: int
    start: int
    end: int                    # last held index (inclusive)
    lifts: list                 # (index of the low point, index where the rise is confirmed)
    placed: bool                # stage 6 or 7 reached inside the episode or at the step after it
    loop: bool = False
    span: tuple = ()            # loop span (low point before the first lift, episode end); empty when no loop
    onset: int = -1             # index where the first lift is confirmed (loops only)


def attempts_of(run: dict, tr: l5.Trace) -> list[Attempt]:
    states = run["states"]
    n = tr.last_live + 1
    starts = [i for i in range(n) if tr.attempts[i] > (tr.attempts[i - 1] if i else 0)]
    out = []
    for k, s in enumerate(starts):
        end = (starts[k + 1] - 1) if k + 1 < len(starts) else tr.last_live
        a = Attempt(cube=tr.ms[s]["cube"], start=s, end=end, started_by=tr.kinds[s - 1] if s else "none")
        same = [t for t in range(s, end + 1) if tr.ms[t]["cube"] == a.cube]
        a.success_at = next((t for t in same if tr.ms[t]["held"] and lv.stage_of(tr.ms[t]) >= SUCCESS_STAGE), -1)
        if not a.success:              # a one-step flicker of the hold flag before a successful lift is no failure
            for t in same[1:]:
                f = states[t]["router"]["fingers"]
                if tr.ms[t - 1]["held"] and not tr.ms[t]["held"]:
                    a.failed_at, a.failure = t, "hold_lost_on_support" if tr.ms[t - 1]["resting"] else "hold_lost_lifted"
                    break
                if f in ("closed_empty", "opening", "open"):
                    a.failed_at, a.failure = t, "closed_empty" if f == "closed_empty" else "reopened"
                    break
            if a.failed_at < 0:
                a.failure = "unresolved"
        out.append(a)
    return out


def chains_of(attempts: list[Attempt], p: Params) -> list[Chain]:
    chains, cur = [], []
    for a in attempts:
        if cur and a.cube != cur[-1].cube:
            chains.append(cur)
            cur = []
        cur.append(a)
        if a.success:
            chains.append(cur)
            cur = []
    if cur:
        chains.append(cur)
    out = []
    for c in chains:
        if len(c) < p.min_chain_attempts:
            continue
        recovered = c[-1].success
        last = c[-1].success_at if recovered else c[-1].end
        first_fail = next(a.failed_at for a in c if not a.success and a.failed_at >= 0) if any(a.failed_at >= 0 for a in c) else c[0].start
        out.append(Chain(cube=c[0].cube, attempts=c, recovered=recovered, span=(c[0].start, last), onset=first_fail,
                         router_attempts=sum(a.started_by == "router" for a in c), failures=[a.failure for a in c if not a.success]))
    return out


def lift_events(gz: list[float], h: float) -> list[tuple[int, int]]:
    """(low index, confirm index) of every rise of at least h that follows a descent of at least h (zig-zag with hysteresis)."""
    if not gz:
        return []
    hi = lo = gz[0]
    lo_i = 0
    state, events = None, []
    for t in range(1, len(gz)):
        g = gz[t]
        if state == "down":
            if g < lo:
                lo, lo_i = g, t
            elif g >= lo + h:
                events.append((lo_i, t))
                state, hi = "up", g
        elif state == "up":
            if g > hi:
                hi = g
            elif g <= hi - h:
                state, lo, lo_i = "down", g, t
        else:                          # no direction yet: a first rise is no lift event (no descent before it)
            hi = max(hi, g)
            if g < lo:
                lo, lo_i = g, t
            if g <= hi - h:
                state, lo, lo_i = "down", g, t
            elif g >= lo + h:
                state, hi = "up", g
    return events


def episodes_of(run: dict, tr: l5.Trace, p: Params) -> list[Episode]:
    n = tr.last_live + 1
    out, i = [], 0
    while i < n:
        m = tr.ms[i]
        if not (m["held"] and lv.stage_of(m) == 5):
            i += 1
            continue
        s, cube = i, m["cube"]
        e = s
        while e + 1 < n and tr.ms[e + 1]["held"] and tr.ms[e + 1]["cube"] == cube:
            e += 1
        gz = [tr.ms[t]["gz"] for t in range(s, e + 1)]
        lifts = [(s + a, s + b) for a, b in lift_events(gz, p.hysteresis_m)]
        placed = any(lv.stage_of(tr.ms[t]) >= 6 for t in range(s, min(e + 1, n - 1) + 1) if tr.ms[t]["cube"] == cube)
        ep = Episode(cube=cube, start=s, end=e, lifts=lifts, placed=placed)
        if len(lifts) >= p.loop_min_lifts:
            ep.loop, ep.span, ep.onset = True, (lifts[0][0], e), lifts[0][1]
        out.append(ep)
        i = e + 1
    return out


def genuine(w: l5.Window, tr: l5.Trace, ep: Episode, p: Params) -> bool:
    """Genuine progress of a negative placement window (the evidence steps of v5.0: the window and the step after it)."""
    s, stop = w.index, min(w.index + w.length, tr.last_live)
    if w.reason_class == "completed":
        return True
    if any(tr.gs[t] > tr.ref_stage[s] for t in range(s + 1, stop + 1)):
        return True
    before = min(tr.ms[t]["gz"] for t in range(ep.start, s + 1))
    if min(tr.ms[t]["gz"] for t in range(s + 1, stop + 1)) <= before - p.genuine_descent_m:
        return True
    return not any(s < c <= stop for _, c in ep.lifts)


@dataclass
class Tag:
    mechanism: str = ""         # grasp_retry | placement_loop | placement_progress | "" (neither)
    role: str = "other"         # problematic | acceptable | ambiguous | other
    instance: int = -1          # index of the chain or episode in the trajectory's lists
    onset: int = -1             # index of the instance onset (for the detection delay)


def tag_windows(run: dict, windows: list[l5.Window], p: Params | None = None, lp: l5.Params | None = None) -> tuple[list[Tag], dict]:
    """One tag per window, and the trajectory's chains and episodes."""
    p, lp = p or Params(), lp or l5.Params()
    tr = l5.trace_of(run, lp)
    chains = chains_of(attempts_of(run, tr), p)
    eps = episodes_of(run, tr, p)
    tags = []
    for w in windows:
        t = Tag()
        s = w.index
        c = next((k for k, c in enumerate(chains) if c.span[0] <= s < c.span[1] or (not c.recovered and c.span[0] <= s <= c.span[1])), None)
        e = next((k for k, ep in enumerate(eps) if ep.start <= s <= ep.end), None)
        if w.mask:
            t.role = "masked"
            if c is not None:
                t.mechanism, t.instance, t.onset = "grasp_retry", c, chains[c].onset
            elif e is not None:
                ep = eps[e]
                t.mechanism = "placement_loop" if ep.loop and ep.span[0] <= s else "placement_progress"
                t.instance, t.onset = e, ep.onset
        elif c is not None:
            ch = chains[c]
            t.mechanism, t.instance, t.onset = "grasp_retry", c, ch.onset
            quick = ch.recovered and ch.span[1] - s <= p.recovery_steps
            t.role = "problematic" if w.label == 1 else ("acceptable" if quick else "ambiguous")
        elif e is not None:
            ep = eps[e]
            t.instance, t.onset = e, ep.onset
            if ep.loop and ep.span[0] <= s:
                t.mechanism = "placement_loop"
                t.role = "problematic" if w.label == 1 else ("acceptable" if genuine(w, tr, ep, p) else "ambiguous")
            else:
                t.mechanism = "placement_progress"
                t.role = "other" if w.label == 1 else ("acceptable" if genuine(w, tr, ep, p) else "ambiguous")
        tags.append(t)
    info = {"chains": [{**{k: v for k, v in asdict(ch).items() if k != "attempts"}, "attempts": len(ch.attempts),
                        "started_by": [a.started_by for a in ch.attempts]} for ch in chains],
            "episodes": [{**asdict(ep), "lifts": len(ep.lifts)} for ep in eps],
            "attempts_total": tr.attempts[tr.last_live]}
    return tags, info
