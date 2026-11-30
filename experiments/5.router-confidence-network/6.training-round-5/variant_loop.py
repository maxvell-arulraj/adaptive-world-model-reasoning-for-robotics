"""One variant rollout of round 5: a geometric setup phase, a hand-over to the router, the observed outcome.

Built on the stage 13 loop of round 3 (``rollout_loop.py``, imported, not edited): the same scenes, the same router
questions, the same rule policy, the same settling check and the same stored step format. What differs:

* A variant is described by **stages**. Each stage drives the scene with a ``driver`` (``rules`` or ``router``) until a
  geometric **trigger** holds (rule phase, finger state, heights and distances in cm), then runs a **script** of
  primitives that establishes the condition of the template: a position servo relative to the cube or the target, a
  push, scripted closes or openings, a yaw rotation, a sideways shift of the cube. After the last stage the router
  drives to the end.
* **The router is asked only at the steps it executes.** Steps driven by the rules or by a script before the first
  router step are stored with the source ``setup:<what>``; a script that runs after the hand-over is stored as
  ``injection:<what>``. Every step stores its observation and its executed action, so the histories of the memory
  network are complete across the hand-over.
* **Early stop on an established loop**: when the last four decision windows are full windows without progress
  (``labels_v5``, 48 router steps), the rollout stops with ``no_progress_stop``.
* A variant whose setup never reaches its trigger, or whose task is finished before the hand-over, stops with
  ``setup_not_reached`` or ``setup_finished`` and holds no sample.

The outcome is never assumed: the labels are computed afterwards from the stored states.
"""
from __future__ import annotations

import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
import rollout_loop as rl  # noqa: E402  (installs the paths of the router tests and the shared modules)
import labels_v5 as l5  # noqa: E402

cl, cn, ter = rl.cl, rl.cn, rl.ter
SETUP_CAP = {"single": 150, "two": 280}      # steps a setup may take before the variant is given up
ROUTER_CAP = {"single": 250, "two": 400}     # router-executed steps after the hand-over
LOOP_WINDOWS = 4                             # consecutive full windows without progress that end a rollout


# ---------------------------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------------------------
def quantities(obs: rl.Observation) -> dict:
    """The numbers a trigger reads, in cm."""
    rec = obs.rec
    return {"phase": obs.view["phase"], "fingers": obs.view["fingers"], "cube": obs.k or 1,
            "gz": 100 * rec["gripper"]["position_xyz"][2], "cube_xy": 100 * rec["cube_rel_gripper"]["distance_xy"],
            "cube_gap": -100 * rec["cube_rel_gripper"]["delta_xyz"][2], "target_xy": 100 * rec["target_rel_gripper"]["distance_xy"]}


def triggered(until: dict, obs: rl.Observation, steps_in_stage: int) -> bool:
    """All conditions of ``until`` hold. Keys: phase, fingers (lists), cube, gz_below, gz_above, target_xy_below,
    cube_xy_below, cube_gap_below, after_steps; an empty dict triggers at once."""
    q = quantities(obs)
    checks = {"phase": lambda v: q["phase"] in v, "fingers": lambda v: q["fingers"] in v, "cube": lambda v: q["cube"] == v,
              "gz_below": lambda v: q["gz"] < v, "gz_above": lambda v: q["gz"] > v, "target_xy_below": lambda v: q["target_xy"] < v,
              "cube_xy_below": lambda v: q["cube_xy"] < v, "cube_gap_below": lambda v: q["cube_gap"] < v,
              "after_steps": lambda v: steps_in_stage >= v}
    return all(checks[k](v) for k, v in until.items())


# ---------------------------------------------------------------------------------------------
# Script primitives
# ---------------------------------------------------------------------------------------------
def grip_of(obs: rl.Observation) -> float:
    return cl.GRIP_CARRY if obs.fingers in ("holding", "closing") else cl.GRIP_EMPTY


def clip(v: float) -> float:
    return round(max(-1.0, min(1.0, v)), 4)


class Primitive:
    name = ""

    def __init__(self, spec: dict, obs: rl.Observation, cm_per_unit: float, context: dict):
        self.spec, self.n, self.cm, self.context = spec, 0, cm_per_unit, context
        self.grip = grip_of(obs)          # kept for the whole primitive: the hold flag can flicker for single steps

    def next(self, obs: rl.Observation) -> list[float] | None:
        """The next action, or None when the primitive is done."""
        raise NotImplementedError


def offset_vector(spec: dict, obs: rl.Observation, ref_to_gripper: tuple[float, float], context: dict | None = None) -> tuple[float, float]:
    """The sideways offset (m) asked by r_cm and angle_deg. ``angle_ref``: ``world`` (default); ``approach`` measures the
    angle from the side of the reference the gripper stands on (0 = that side, 180 = beyond the reference); ``drift``
    from the direction in which the arm drifts sideways during a lowering step (measured by ``probe_drift``);
    ``gripper_yaw`` from the yaw of the gripper."""
    ref = spec.get("angle_ref")
    base = (math.atan2(ref_to_gripper[1], ref_to_gripper[0]) if ref == "approach" else (context or {}).get("drift_azimuth", 0.0) if ref == "drift"
            else float(obs.rec["gripper"]["yaw"]) if ref == "gripper_yaw" else 0.0)
    a = base + math.radians(spec.get("angle_deg", 0.0))
    r = spec.get("r_cm", 0.0) / 100
    return r * math.cos(a), r * math.sin(a)


class Servo(Primitive):
    """Move the gripper (ref cube) or the held cube (ref target) to the reference plus a sideways offset, and to a height."""
    name = "servo"

    def __init__(self, spec, obs, cm_per_unit, context):
        super().__init__(spec, obs, cm_per_unit, context)
        d = self.delta(obs)
        self.offset = offset_vector(spec, obs, (-d[0], -d[1]), context)

    def delta(self, obs) -> tuple[float, float]:
        """Reference minus the moved body, sideways (m)."""
        key = "cube_rel_gripper" if self.spec["ref"] == "cube" else ("target_rel_cube" if obs.fingers == "holding" else "target_rel_gripper")
        return tuple(obs.rec[key]["delta_xyz"][:2])

    def next(self, obs):
        d = self.delta(obs)
        ex, ey = 100 * (d[0] + self.offset[0]), 100 * (d[1] + self.offset[1])
        h = self.spec.get("height_cm")
        ez = 0.0 if h is None else h - 100 * obs.rec["gripper"]["position_xyz"][2]
        tol = self.spec.get("tol_cm", 0.2)
        if self.spec.get("z_after_xy") and math.hypot(ex, ey) > 1.0 and self.n < self.spec.get("max_steps", 30):
            self.n += 1                                # sideways travel first, at the current height
            return [clip(ex / self.cm), clip(ey / self.cm), 0.0, 0.0, self.grip]
        if (math.hypot(ex, ey) <= tol and abs(ez) <= 0.4) or self.n >= self.spec.get("max_steps", 30):
            return None
        self.n += 1
        return [clip(ex / self.cm), clip(ey / self.cm), clip(ez / self.cm), 0.0, self.grip]


class LowerUntilRest(Primitive):
    """Lower the held cube gently until it rests on its support or no longer descends."""
    name = "lower_until_rest"

    def next(self, obs):
        resting = obs.place[f"resting_{obs.k}"] if obs.k else obs.rec["cube"]["state"] == "on_table"
        z = obs.rec["cube"]["position_xyz"][2]
        stuck = self.n >= 2 and self.prev - z < 0.001
        if resting or stuck or self.n >= self.spec.get("max_steps", 30):
            return None
        self.n, self.prev = self.n + 1, z
        return [0.0, 0.0, -0.3, 0.0, self.grip]


class Fixed(Primitive):
    """A fixed action repeated for ``steps`` steps: push, move, close, open, yaw, hold."""

    def __init__(self, spec, obs, cm_per_unit, context):
        super().__init__(spec, obs, cm_per_unit, context)
        self.name = spec["op"]
        d = obs.rec["cube_rel_gripper"]["delta_xyz"]
        self.direction = offset_vector({**spec, "r_cm": 100.0}, obs, (-d[0], -d[1]), context)

    def next(self, obs):
        s = self.spec
        if self.n >= s.get("steps", 1) or (s.get("until_hold") and obs.fingers == "holding"):
            return None
        self.n += 1
        op = s["op"]
        if op == "close":
            return list(rl.CLOSE_ACTION)
        if op == "open":
            return list(rl.OPEN_ACTION)
        if op == "yaw":
            return [0.0, 0.0, 0.0, float(s.get("direction", 1)), self.grip]
        if op == "push":
            m = s["magnitude"]
            return [clip(m * self.direction[0]), clip(m * self.direction[1]), clip(s.get("z", 0.0)), 0.0, self.grip]
        if op == "move":
            return [clip(v) for v in s["action"][:3]] + [0.0, s.get("grip", self.grip)]
        return [0.0, 0.0, 0.0, 0.0, self.grip]      # hold


class ProbeDrift(Primitive):
    """One lowering step and one lifting step: the sideways displacement of the lowering step is the drift of the arm at
    this place (direction and size are stored in the context for the offsets that follow)."""
    name = "probe_drift"

    def next(self, obs):
        p = obs.rec["gripper"]["position_xyz"]
        if self.n == 0:
            self.start = p
        elif self.n == 1:
            dx, dy = p[0] - self.start[0], p[1] - self.start[1]
            self.context["drift_azimuth"] = math.atan2(dy, dx)
            self.context["drift_cm_per_step"] = round(100 * math.hypot(dx, dy), 2)
            self.context["drift_deg"] = round(math.degrees(math.atan2(dy, dx)), 1)
        else:
            return None
        self.n += 1
        return [0.0, 0.0, -0.95 if self.n == 1 else 0.95, 0.0, self.grip]


class YawTo(Primitive):
    """Rotate the gripper until the yaw misalignment to the cube (symmetric, 0 to 45 degrees) reaches ``target_deg``."""
    name = "yaw_to"

    def __init__(self, spec, obs, cm_per_unit, context):
        super().__init__(spec, obs, cm_per_unit, context)
        self.direction, self.prev = 1.0, None

    def next(self, obs):
        mis = abs(obs.view["yaw_rel_sym_deg"])
        if mis >= self.spec["target_deg"] or self.n >= self.spec.get("max_steps", 45):
            return None
        if self.prev is not None and mis < self.prev - 0.05 and self.n <= 3:
            self.direction = -self.direction           # the first steps went the wrong way
        self.n, self.prev = self.n + 1, mis
        return [0.0, 0.0, 0.0, self.direction, self.grip]


PRIMITIVES = {"probe_drift": ProbeDrift, "yaw_to": YawTo, "servo": Servo, "lower_until_rest": LowerUntilRest, "push": Fixed, "move": Fixed, "close": Fixed, "open": Fixed,
              "yaw": Fixed, "hold": Fixed}


def condition_record(obs: rl.Observation) -> dict:
    """The geometry reached by a script, stored so that every variant shows the condition it really started from."""
    q = quantities(obs)
    return {"phase": q["phase"], "fingers": q["fingers"], "cube": q["cube"], "gripper_height_cm": round(q["gz"], 1),
            "cube_offset_xy_cm": round(q["cube_xy"], 2), "cube_gap_cm": round(q["cube_gap"], 2), "target_offset_xy_cm": round(q["target_xy"], 2),
            "cube_to_target_xy_cm": round(100 * obs.rec["target_rel_cube"]["distance_xy"], 2),
            "held": obs.rec["gripper"].get("held_block") is not None, "closure": round(float(obs.rec["gripper"]["closure"]), 2),
            "yaw_rel_sym_deg": obs.view["yaw_rel_sym_deg"]}


# ---------------------------------------------------------------------------------------------
# One variant
# ---------------------------------------------------------------------------------------------
def run_variant(spec: dict, router: rl.Router | None, out_dir: Path, cm_per_unit: float = cl.CM_PER_UNIT, quiet: bool = False) -> dict:
    """Run one variant of the manifest and write <out_dir>/<id>/<id>.{json,log}.

    ``spec``: id, split, family, category, origin, level, kind, episodes, yaw, seed, stages (list of {driver, until, script}).
    Without a router (dry run) the rule policy executes the steps that the router would execute; the sources then read
    ``rules`` and the trajectory holds no sample.
    """
    rl.install_stage13()
    rid = spec["id"]
    run_dir = out_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    partial = run_dir / ".partial"
    partial.write_text(datetime.datetime.now().isoformat(timespec="seconds"))
    log_file = (run_dir / f"{rid}.log").open("w")

    def log(line: str = "") -> None:
        if not quiet:
            print(line)
        log_file.write(line + "\n")
        log_file.flush()

    t_start = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    scene = rl.make_scene(spec["kind"], spec["episodes"])
    stages = spec["stages"]
    yaw = spec.get("yaw", "geometric")
    label_params = l5.Params()
    log(f"Round 5 variant {rid}: family {spec['family']} ({spec['category']}, {spec['origin']}), level {spec['level']}, {scene.kind} scene, "
        f"episodes {spec['episodes']}, yaw {yaw}, seed {spec['seed']}, router {'on' if router else 'off (dry run)'}, "
        f"{datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"stages: {json.dumps(stages)}")

    states: list[dict] = []
    context: dict = {}                               # values measured by one primitive and read by the next (the drift)
    events: list[dict] = []
    stage_i, steps_in_stage, script = 0, 0, None
    handed_over, handover_step, router_steps = False, None, 0
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    attempts, prev_fingers = 0, None
    completion_at_stop = None
    t = 0
    while True:
        obs = scene.observe()
        injection_event = None
        scripted = None
        while scripted is None:                       # the script of the current stage, when its trigger holds
            if script is None:
                if stage_i >= len(stages) or not triggered(stages[stage_i].get("until", {}), obs, steps_in_stage):
                    break
                script = [dict(s) for s in stages[stage_i].get("script", [])]
                events.append({"stage": stage_i, "step": t, "after_handover": handed_over, "at_trigger": condition_record(obs)})
                log(f"  >>> stage {stage_i} triggered at step {t}: {events[-1]['at_trigger']}")
            while script:
                item = script[0]
                if item["op"] == "nudge":
                    d = obs.rec["cube_rel_gripper"]["delta_xyz"]
                    dx, dy = offset_vector(item, obs, (-d[0], -d[1]), context)
                    scene.nudge_cube(obs.k or 1, [dx, dy])
                    injection_event = {"name": "nudge", "step": t, "shift_cm": item["r_cm"], "kind": "state"}
                    obs = scene.observe()
                    script.pop(0)
                    continue
                if "_prim" not in item:
                    item["_prim"] = PRIMITIVES[item["op"]](item, obs, cm_per_unit, context)
                action = item["_prim"].next(obs)
                if action is None:
                    script.pop(0)
                    continue
                scripted = (action, item["_prim"].name)
                break
            if scripted is None:                       # the script is finished: the condition is established
                events[-1]["reached"] = {**condition_record(obs), **{k: v for k, v in context.items() if k != "drift_azimuth"}}
                events[-1]["script_steps"] = t - events[-1]["step"]
                log(f"  >>> stage {stage_i} condition reached at step {t}: {events[-1]['reached']}")
                script, stage_i, steps_in_stage = None, stage_i + 1, 0

        view = obs.view
        entry = {"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **rl.strip_inputs(obs.rec),
                 **scene.entry_extras(obs), "router": view, "injection_event": injection_event, "timing": {}}
        completion = scene.completion(obs)
        entry["completion"] = completion
        if view["fingers"] == "closing" and prev_fingers not in ("closing", "holding"):
            attempts += 1
        prev_fingers = view["fingers"]
        driver = stages[stage_i].get("driver", "rules") if stage_i < len(stages) else "router"
        by_router = scripted is None and driver == "router"

        if completion["rules_finished"]:
            stop = "finished" if handed_over else "setup_finished"
        elif not handed_over and t >= SETUP_CAP[scene.kind]:
            stop = "setup_not_reached"
        elif router_steps >= ROUTER_CAP[scene.kind]:
            stop = "step_cap"
        elif scripted is None and view["situation"] == previous_text:
            stalled += 1
            if stalled >= rl.STALL_STEPS:
                stop = "stalled" if by_router else "setup_stalled"     # the rule policy itself stands still during a setup
        else:
            stalled = 0
        previous_text = view["situation"]
        if stop is None and by_router and router is not None and router_steps >= LOOP_WINDOWS * label_params.window and router_steps % label_params.window == 0:
            entry["labels"] = None
            provisional = {"states": states + [entry], "summary": {"stop_reason": "step_cap", "stable_success": False}, "driver": "router"}
            last = l5.label_windows(provisional, label_params)[0][-LOOP_WINDOWS:]
            if (len(last) == LOOP_WINDOWS and all(w.reason == "prolonged_no_progress" for w in last)
                    and all(a.index + a.length == b.index for a, b in zip(last, last[1:])) and last[-1].index + last[-1].length == len(states)):
                stop = "no_progress_stop"
        if stop is not None:
            entry["labels"] = None
            states.append(entry)
            completion_at_stop = completion
            log(f"[step {t}] {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break

        t0 = time.perf_counter()
        proposal, labels, score = None, None, None
        view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = None, None, None, None
        if by_router and router is not None:
            proposal = router.decide(view, scene)
            choice = proposal["next_action"]["choice"]
            if choice == view["phase"] and proposal["movement_answers"] is not None and view["expected_move"] is not None:
                score = ter.score_movement({k: {"choice": v["choice"]} for k, v in proposal["movement_answers"].items()}, view["expected_move"])
            labels = cn.labels_from_score(choice == view["phase"], score)
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = \
                proposal["next_action"], proposal["movement_answers"], proposal["move"], score
        entry["labels"] = labels

        extras: dict = {}
        if scripted is not None:
            action, source = list(scripted[0]), f"{'injection' if handed_over else 'setup'}:{scripted[1]}"
            applied_choice, applied_move = None, None
        else:
            if proposal is not None:
                applied_choice, applied_move, source = proposal["next_action"]["choice"], proposal["move"], "router"
            else:
                rd = rl.rules_decision(view)
                applied_choice, applied_move = rd["next_action"]["choice"], rd["move"]
                source = "rules" if handed_over or by_router else "setup:rules"
            action, extras = scene.action(applied_choice, applied_move, obs, cm_per_unit)
            if yaw == "geometric" and applied_choice in cn.YAW_ACTIONS and not extras.get("clearance"):
                action[3] = round(cn.yaw_target(obs.rec["cube_rel_gripper"]["yaw_rel_sym"]), 4)
            finished_answers = finished_answers + 1 if (applied_choice == rl.FINISHED and source == "router") else 0
        if by_router:
            if not handed_over:
                handed_over, handover_step = True, t
                log(f"  >>> hand-over to the router at step {t}: {condition_record(obs)}")
            router_steps += 1
        entry["action"] = {"values": action, "source": source, "applied_choice": applied_choice, "applied_move": applied_move, **extras}
        realized = scene.step(action)
        entry["realized"] = realized
        entry["timing"] = {"next_action_seconds": proposal["next_action"]["seconds"] if proposal else 0.0,
                           "movement_seconds": proposal["movement_seconds"] if proposal else 0.0,
                           "simulator_seconds": realized.pop("simulator_seconds"), "step_seconds": time.perf_counter() - t0}
        states.append(entry)
        if proposal is not None:
            ok = "OK   " if proposal["next_action"]["choice"] == view["phase"] else "WRONG"
            ans = f"{ok} {proposal['next_action']['choice']!r} p={proposal['next_action']['p']:.2f}"
            mv = proposal["move"]
            move_txt = "-" if mv is None else mv["axes"] + " " + " ".join(f"{ax}{mv['signs'][ax]}{mv['steps_cm'][ax]}" for ax in mv["signs"])
        else:
            ans, move_txt = "(router not asked)", "-"
        cube_txt = f"cube {obs.k} " if obs.k else ""
        log(f"[step {t:>3}] {cube_txt}{view['fingers']:<12} {view['phase']:<32} | {ans} | {move_txt:<12} | {source:<22} a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f}")
        if finished_answers >= rl.FINISHED_PATIENCE:
            stop = "router_finished"
            completion_at_stop = completion
            t += 1
            final = scene.observe()
            states.append({"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **rl.strip_inputs(final.rec),
                           **scene.entry_extras(final), "router": dict(final.view), "injection_event": None, "timing": {}, "labels": None,
                           "completion": scene.completion(final)})
            log(f"  stop ({stop})")
            break
        t += 1
        steps_in_stage += 1

    stable = None
    if stop in ("finished", "router_finished") or (handed_over and completion_at_stop.get("simulator_success")):
        settle_entries, stable = rl.settle(scene, log, states[-1]["step"] + 1)
        states += settle_entries
    for s in states:
        s["router"].pop("state_text", None)

    sources: dict = {}
    for s in states:
        if "action" in s:
            src = s["action"]["source"].split(":")[0]
            sources[src] = sources.get(src, 0) + 1
    judged = [s for s in states if s.get("labels")]
    summary = {"stop_reason": stop, "steps": max(s["step"] for s in states if not s.get("settle")), "handover_step": handover_step,
               "router_steps": router_steps, "setup_valid": handed_over, "events": events,
               "injections_actual": [{"name": f"stage_{e['stage']}", "step": e["step"], "steps": e.get("script_steps", 0)} for e in events if e["after_handover"]],
               "completion_at_stop": completion_at_stop, "stable": stable, "stable_success": bool(stable and stable["stable_success"]),
               "grasp_attempts": attempts, "executed_sources": sources, "judged_steps": len(judged),
               "router_flag": sum(s["labels"]["flag"] for s in judged), "task": scene.task_check(),
               "wall_seconds": round(time.perf_counter() - t_start, 1)}
    log("\n--- summary ---")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    out = {"id": rid, "spec": spec, "generated": stamp, "schema": rl.SCHEMA, "scene": scene.kind, "episodes": spec["episodes"], "driver": "router",
           "round": 5, "policy_note": "setup:<what> steps are executed by the rule policy or a script before the hand-over and the router is "
                                      "not asked; router steps are asked and executed; injection:<what> steps are scripts after the hand-over",
           "router_model": router.model_id if router else None, "question_wording": rl.rm.qw.wording_record(rl.rm.WORDING),
           "rule_margin": rl.rm.margin_record("both"), "geometry": rl.geometry_record(), "yaw_option": yaw,
           "stop_rules": {"setup_cap": SETUP_CAP[scene.kind], "router_cap": ROUTER_CAP[scene.kind], "stall_steps": rl.STALL_STEPS,
                          "finished_patience": rl.FINISHED_PATIENCE, "loop_windows": LOOP_WINDOWS, "window": label_params.window},
           "mapping": {"cm_per_unit": cm_per_unit, "action_meaning": cl.ACTION_MEANING}, "summary": summary, "states": states}
    (run_dir / f"{rid}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {run_dir / (rid + '.json')} in {summary['wall_seconds']} s")
    log_file.close()
    partial.unlink(missing_ok=True)
    return out
