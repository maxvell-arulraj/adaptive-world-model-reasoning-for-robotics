"""The closed loop of the adaptive reasoning system: System 1 (OpenJev router) + confidence gate + world-model branch (LeWM + CEM).

Reference configuration: test 14 of the OpenJev experiment, the latest completed router test. Its loop is
``rollout_loop.run_rollout`` of experiment 5 round 3 on the stage 13 code (step options 0.5 and 2 cm, wording
``two_options``, rule margin, lift and carry at 12 cm; one cube from the first state of a dataset episode, or two cubes),
which this module imports unchanged: the scenes, the router questions, the rule check of every proposal, the
injections, the stop rules, the settling check and the stored step format are the same. The loop body below follows
``run_rollout`` line by line; the one difference is what happens when the monitor asks for an intervention:

* test 14: the step is handed to the rule policy, a stand-in for the computed path;
* here (``mode="adaptive"``): the step goes to the **world-model branch** (``planner.WorldModelBranch``): a CEM plan of
  LeWM toward the goal frame, whose first ``exec_steps`` actions are executed (the router is not asked during those
  steps); System 1 then proposes again and the gate judges again.

Per step the loop decides as follows (``mode="adaptive"``):

1. an active injection of the perturbation plan executes its own action (as in ``run_rollout``);
2. otherwise, while actions of the last world-model plan are still committed, the next one is executed;
3. otherwise the router proposes; the gate scores the proposal (score, threshold, scope); ``accept`` executes the
   router's proposal (with the geometric yaw on the approach actions, the test 14 default), ``reject`` calls the
   world-model branch.

The hand-over is bounded (``max_plans_in_row``, ``cooldown_steps``; the entry point uses 3 and 12): after that many
world-model plans without a System 1 step in between, the next rejection is overridden and System 1 executes for
``cooldown_steps`` steps (the rejections are logged with the override, not applied). The gate was trained on histories
of router-executed steps; after world-model steps its inputs leave that distribution, and the cooldown (the length of
one label window) gives it a System 1 history again before it can hand over once more.

``mode="shadow"`` scores every proposal but always executes System 1 (the test 14 shadow mode); ``mode="router_only"``
runs System 1 alone. ``mode="policy"`` runs another controller in the seat of System 1 (``actor``: the continuous policy,
LeWM + CEM alone, fast LeWM + CEM alone; see ``model-comparison/actors.py``): same scenes, injections, stop rules and
settling check, the router is not asked. A prebuilt ``scene`` (light scenes of ``model-comparison``) and an explicit
``goals`` source for the world-model branch (two-cube scenes included) can be passed in. Every step is written to ``decisions.jsonl`` (router choice, gate score and decision, branch,
final action) and to the text log; the rollout JSON keeps the ``run_rollout`` format with the gate judgement and the
plan records added, so that ``labels_v3.label_rollout`` reads it unchanged.
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import paths

paths.add_paths(router=True)
import labels_v3 as lv  # noqa: E402
import rollout_loop as rl  # noqa: E402

cn, cl, ter, st, ee, rm = rl.cn, rl.cl, rl.ter, rl.st, rl.ee, rl.rm
MODES = ("adaptive", "shadow", "router_only", "policy")
SCHEMA = rl.SCHEMA
WM_SOURCE = "world_model"


class ScriptedRouter:
    """A stand-in for OpenJev in the fast tests only: answers the rule label with probability 1 (no language model)."""

    model_id = "scripted (rule policy answering as the router; tests only)"

    def decide(self, view: dict, scene) -> dict:
        out = rl.rules_decision(view)
        choice = out["next_action"]["choice"]
        out["next_action"]["probabilities"] = {a: (1.0 if a == choice else 0.0) for a in cn.ACTIONS}
        return out

    def warm_up(self, view: dict, scene, n: int = 3) -> None:
        return None


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def run_episode(spec: dict, router, out_dir: Path, gate=None, branch=None, mode: str = "adaptive", yaw: str = "geometric",
                cm_per_unit: float = cl.CM_PER_UNIT, quiet: bool = False, extra: dict | None = None, max_plans_in_row: int = 0,
                cooldown_steps: int = 0, actor=None, scene=None, goals=None) -> dict:
    """One closed-loop episode described by ``spec`` (id, kind single | two, episodes, plan, severity, seed, optional
    max_steps); writes ``<out_dir>/<id>/`` with ``<id>.json``, ``<id>.log``, ``decisions.jsonl`` and ``summary.json``."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    if mode in ("adaptive", "shadow") and gate is None:
        raise ValueError(f"mode {mode} needs a gate")
    if mode == "adaptive" and branch is None:
        raise ValueError("mode adaptive needs the world-model branch")
    if mode == "policy" and actor is None:
        raise ValueError("mode policy needs an actor")
    rl.install_stage13()
    rid = spec["id"]
    run_dir = Path(out_dir) / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    partial = run_dir / ".partial"
    partial.write_text(datetime.datetime.now().isoformat(timespec="seconds"))
    log_file = (run_dir / f"{rid}.log").open("w")
    dec_file = (run_dir / "decisions.jsonl").open("w")

    def log(line: str = "") -> None:
        if not quiet:
            print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    t_start = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    scene = scene if scene is not None else rl.make_scene(spec["kind"], spec["episodes"])
    if mode == "adaptive" and scene.kind != "single" and goals is None:
        raise ValueError("the world-model branch supports single-cube scenes only (single-cube LeWM checkpoint, single-cube goal frames); "
                         "run two-cube scenes in shadow or router_only mode")
    rng = np.random.default_rng(int(spec["seed"]))
    plan = rl.make_plan(spec.get("plan", []), spec.get("severity", "moderate"))
    max_steps = spec.get("max_steps") or max(250 if scene.kind == "single" else 400, 3 * scene.expert_steps)
    log(f"Adaptive world model episode {rid}: {scene.kind} scene, episodes {spec['episodes']}, mode {mode}, plan {spec.get('plan', [])} "
        f"({spec.get('severity', 'moderate')}), seed {spec['seed']}, router {getattr(router, 'model_id', type(router).__name__)}, yaw {yaw}, "
        f"{datetime.datetime.now().isoformat(timespec='seconds')}")
    if gate is not None:
        log(f"gate: {json.dumps(gate.describe())}")
        gate.reset()
    if branch is not None and mode == "adaptive":
        if goals is not None:
            branch.reset(goals=goals)
        else:
            branch.reset(spec["episodes"][0])
        log(f"world-model branch: {json.dumps(branch.settings)}")
    if actor is not None:
        actor.reset(goals=goals)
        log(f"actor: {json.dumps(actor.settings)}")
    log(f"geometry: {json.dumps(rl.geometry_record())}")
    log(f"stop at {max_steps} steps, after {rl.STALL_STEPS} unchanged steps, or after {rl.FINISHED_PATIENCE} executed 'finished' answers")

    states: list[dict] = []
    injections_actual: list[dict] = []
    pending = list(plan)
    active: dict | None = None
    committed: list[list[float]] = []          # actions of the last world-model plan not yet executed
    committed_plan: dict | None = None
    plans: list[dict] = []
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    attempts, prev_fingers, prev_source = 0, None, None
    plans_in_row, cooldown_left = 0, 0           # bounded hand-over (max_plans_in_row = 0: unbounded)
    first_close_yaw = None
    completion_at_stop = None
    counts = {"system1": 0, "world_model": 0, "policy": 0, "injection": 0, "router_asked": 0, "judged": 0, "gate_reject": 0, "gate_above_threshold": 0,
              "gate_out_of_scope_above": 0, "shadow_would_reject": 0, "gate_reject_overridden": 0}
    t = 0
    log("\n" + "=" * 120 + "\nper step: [cube] fingers, rule label | router proposal p | gate score/threshold decision | branch | final action\n" + "=" * 120)
    while True:
        obs = scene.observe()
        injection_event = None
        if active is None and pending:
            cand = pending[0]
            if cand.trigger(obs, t, rng, {}):
                body = cand.start(obs, t, rng)
                pending.pop(0)
                record = {"name": cand.name, "step": t, "severity": cand.severity, **body.get("details", {})}
                if "state" in body:
                    scene.nudge_cube(obs.k or 1, body["state"]["nudge_xy"])
                    record["kind"] = "state"
                    injection_event = record
                    obs = scene.observe()
                    log(f"  >>> injection {cand.name} at step {t} (state change): {body.get('details')}")
                if body.get("actions"):
                    active = {"name": cand.name, "actions": list(body["actions"]), "started": t, "n": len(body["actions"])}
                    record["kind"] = "actions"
                    record["steps"] = len(body["actions"])
                    log(f"  >>> injection {cand.name} starts at step {t} for {len(body['actions'])} steps: {body.get('details')}")
                injections_actual.append(record)
                if active is not None or injection_event is not None:
                    committed, committed_plan = [], None        # a disturbance cancels the rest of a plan
                    if actor is not None:
                        actor.cancel()
        view = obs.view
        entry = {"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **rl.strip_inputs(obs.rec),
                 **scene.entry_extras(obs), "router": view, "injection_event": injection_event, "timing": {}}
        completion = scene.completion(obs)
        entry["completion"] = completion
        entry["handled_cube"] = obs.k or 1
        if actor is not None:
            actor.observe(obs, entry)
        if gate is not None:
            gate.observe(entry)
        if t == 0:
            log("  state:\n" + "\n".join("  | " + ln for ln in view["state_text"].splitlines()))
        if view["fingers"] == "closing" and prev_fingers not in ("closing", "holding"):
            attempts += 1
            if first_close_yaw is None:
                first_close_yaw = view["yaw_rel_sym_deg"]
        prev_fingers = view["fingers"]
        if completion["rules_finished"]:
            stop = "finished"
        elif t >= max_steps:
            stop = "step_cap"
        elif active is None and view["situation"] == previous_text:
            stalled += 1
            if stalled >= rl.STALL_STEPS:
                stop = "stalled"
        else:
            stalled = 0
        previous_text = view["situation"]
        if stop is not None:
            entry["labels"] = None
            states.append(entry)
            completion_at_stop = completion
            log(f"[step {t}] {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break

        t0 = time.perf_counter()
        proposal, labels, score, judgement, plan_rec, policy_rec = None, None, None, None, None, None
        in_committed = active is None and bool(committed)
        if not in_committed and router is not None:
            proposal = router.decide(view, scene)
            counts["router_asked"] += 1
            choice = proposal["next_action"]["choice"]
            if choice == view["phase"] and proposal["movement_answers"] is not None and view["expected_move"] is not None:
                score = ter.score_movement({k: {"choice": v["choice"]} for k, v in proposal["movement_answers"].items()}, view["expected_move"])
            labels = cn.labels_from_score(choice == view["phase"], score)
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = \
                proposal["next_action"], proposal["movement_answers"], proposal["move"], score
        else:
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = None, None, None, None
        entry["labels"] = labels

        if gate is not None and proposal is not None:
            t_net = time.perf_counter()
            ctx = obs.context()
            features = np.concatenate([cn.build_observation(obs.rec, view["fingers"], SCHEMA, ctx),
                                       cn.build_router_block(proposal["next_action"], proposal["movement_answers"], SCHEMA)])
            judgement = gate.judge(features)
            judgement["seconds"] = time.perf_counter() - t_net
            judgement["rule_flag"] = labels["flag"]
            judgement["mode"] = mode
            counts["judged"] += 1
            counts["gate_above_threshold"] += int(judgement["above_threshold"])
            counts["gate_out_of_scope_above"] += int(judgement["above_threshold"] and not judgement["in_scope"])
            if mode == "shadow":
                counts["shadow_would_reject"] += int(judgement["intervene"])
            entry["gate"] = judgement
            entry["network"] = {k: judgement[k] for k in ("score", "yaw", "threshold", "intervene", "history_len", "seconds", "rule_flag")}

        if active is not None:
            action, source = list(active["actions"].pop(0)), f"injection:{active['name']}"
            applied_choice, applied_move = None, None
            entry["injection_step"] = {"name": active["name"], "index": active["n"] - len(active["actions"]) - 1, "of": active["n"]}
            extras = {}
            branch_name = "injection"
            if not active["actions"]:
                active = None
        elif mode == "policy":
            action, policy_rec = actor.act(obs, scene, entry, t)
            action = [float(v) for v in action]
            source, applied_choice, applied_move, extras = actor.name, None, None, {}
            branch_name = "policy"
        elif in_committed:
            action = committed.pop(0)
            source, applied_choice, applied_move, extras = WM_SOURCE, None, None, {}
            branch_name = "world_model"
            plan_rec = {"plan_id": committed_plan["plan_id"], "index_in_plan": committed_plan["exec_steps"] - len(committed) - 1, "committed": True}
            finished_answers = 0
        else:
            reject = bool(mode == "adaptive" and judgement is not None and judgement["intervene"])
            override = None
            if reject and cooldown_left > 0:
                override = "cooldown"
            elif reject and max_plans_in_row and plans_in_row >= max_plans_in_row:
                override = "plan_limit"
                cooldown_left = cooldown_steps
            if override is not None:
                reject = False
                counts["gate_reject_overridden"] += 1
                judgement["override"] = override
            if reject:
                plans_in_row += 1
                counts["gate_reject"] += 1
                frame = scene.env.render(camera="front_pixels")
                actions, rec = branch.plan(frame, entry, t, consecutive=(prev_source == WM_SOURCE))
                rec["gate_score"] = judgement["score"]
                plans.append(rec)
                committed_plan = rec
                action, committed = list(actions[0]), [list(a) for a in actions[1:]]
                source, applied_choice, applied_move, extras = WM_SOURCE, None, None, {}
                branch_name = "world_model"
                plan_rec = {"plan_id": rec["plan_id"], "index_in_plan": 0, "committed": False, "goal_index": rec["goal_index"],
                            "elite_cost": rec["elite_cost"], "start_goal_distance": rec["start_goal_distance"], "plan_seconds": rec["plan_seconds"]}
                finished_answers = 0
            else:
                applied_choice, applied_move, source = proposal["next_action"]["choice"], proposal["move"], "router"
                action, extras = scene.action(applied_choice, applied_move, obs, cm_per_unit)
                if applied_choice in cn.YAW_ACTIONS and not extras.get("clearance"):
                    if yaw == "geometric" or judgement is None:
                        action[3] = round(cn.yaw_target(obs.rec["cube_rel_gripper"]["yaw_rel_sym"]), 4)
                    else:
                        action[3] = round(judgement["yaw"], 4)
                finished_answers = finished_answers + 1 if applied_choice == rl.FINISHED else 0
                branch_name = "system1"
                plans_in_row = 0
                if cooldown_left > 0:
                    cooldown_left -= 1
        counts[branch_name] += 1
        entry["action"] = {"values": action, "source": source, "applied_choice": applied_choice, "applied_move": applied_move, **extras}
        entry["branch"] = branch_name
        if plan_rec is not None:
            entry["world_model"] = plan_rec
        if policy_rec is not None:
            entry["policy"] = policy_rec
        realized = scene.step(action)
        entry["realized"] = realized
        entry["timing"] = {"next_action_seconds": proposal["next_action"].get("seconds", 0.0) if proposal else 0.0,
                           "movement_seconds": proposal.get("movement_seconds", 0.0) if proposal else 0.0,
                           "network_seconds": judgement["seconds"] if judgement else 0.0,
                           "plan_seconds": plan_rec.get("plan_seconds", 0.0) if plan_rec else 0.0,
                           "policy_seconds": policy_rec.get("seconds", 0.0) if policy_rec else 0.0,
                           "simulator_seconds": realized.pop("simulator_seconds"), "step_seconds": time.perf_counter() - t0}
        states.append(entry)
        if gate is not None:
            gate.update(cn.build_observation(obs.rec, view["fingers"], SCHEMA, obs.context()), action)
        if source == WM_SOURCE and not committed and committed_plan is not None:
            d_after = branch.after_block(scene.env.render(camera="front_pixels"))
            entry["world_model"]["after_block_goal_distance"] = d_after
        prev_source = source

        # per-step record and log line
        rec_out = {"step": t, "cube": obs.k, "fingers": view["fingers"], "rule_phase": view["phase"],
                   "router": None if proposal is None else {"choice": proposal["next_action"]["choice"], "p": proposal["next_action"]["p"],
                                                            "move": proposal["move"], "rule_flag": labels["flag"]},
                   "gate": None if judgement is None else {**{k: judgement[k] for k in ("score", "threshold", "above_threshold", "in_scope", "decision")},
                                                           "override": judgement.get("override")},
                   "branch": branch_name, "source": source, "world_model": plan_rec, "policy": policy_rec,
                   "action": [round(float(v), 4) for v in action]}
        dec_file.write(json.dumps(rec_out, default=_jsonable) + "\n")
        dec_file.flush()
        if proposal is not None:
            ok = "OK   " if proposal["next_action"]["choice"] == view["phase"] else "WRONG"
            ans = f"{ok} {proposal['next_action']['choice']!r} p={proposal['next_action']['p']:.2f}"
        elif policy_rec is not None:
            ans = f"{actor.name}" + (f" plan {policy_rec['plan_id']} ({policy_rec.get('plan_seconds', 0):.2f} s)" if policy_rec.get("planned") else "")
        else:
            ans = "(router not asked)"
        g_txt = "-" if judgement is None else f"gate {judgement['score']:.3f}/{judgement['threshold']:.3f} {judgement['decision']}" + (
            "" if judgement["in_scope"] else " (out of scope)") + (f" overridden ({judgement['override']})" if judgement.get("override") else "")
        wm_txt = "" if plan_rec is None else (f" plan {plan_rec['plan_id']}.{plan_rec['index_in_plan']}" + (
            f" goal {plan_rec['goal_index']} cost {plan_rec['elite_cost']:.2f} ({plan_rec['plan_seconds']:.2f} s)" if not plan_rec["committed"] else ""))
        cube_txt = f"cube {obs.k} " if obs.k else ""
        log(f"[step {t:>3}] {cube_txt}{view['fingers']:<12} {view['phase']:<32} | {ans} | {g_txt} | {branch_name}{wm_txt} | a={[round(float(v), 3) for v in action]} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f}")
        if finished_answers >= rl.FINISHED_PATIENCE:
            stop = "router_finished"
            completion_at_stop = completion
            log(f"  stop ({stop}): {finished_answers} 'finished' answers executed in a row while the rules say {view['phase']!r}")
            t += 1
            final = scene.observe()
            states.append({"step": t, "time": float(scene.env._data.time), "success": bool(scene.env._success), **rl.strip_inputs(final.rec),
                           **scene.entry_extras(final), "router": dict(final.view), "injection_event": None, "timing": {}, "labels": None,
                           "completion": scene.completion(final)})
            break
        t += 1

    stable = None
    if stop in ("finished", "router_finished") or completion_at_stop.get("simulator_success"):
        settle_entries, stable = rl.settle(scene, log, states[-1]["step"] + 1)
        states += settle_entries
    for s in states:
        s["router"].pop("state_text", None)

    judged = [s for s in states if s.get("labels")]
    gate_states = [s["gate"] for s in states if s.get("gate")]
    step_s = [s["timing"]["step_seconds"] for s in states if s.get("timing", {}).get("step_seconds")]
    summary = {"stop_reason": stop, "steps": max(s["step"] for s in states if not s.get("settle")), "expert_steps": scene.expert_steps,
               "completion_at_stop": completion_at_stop, "stable": stable, "stable_success": bool(stable and stable["stable_success"]),
               "injections_planned": spec.get("plan", []), "injections_actual": injections_actual, "plan_left": [p.name for p in pending],
               "grasp_attempts": attempts, "yaw_offset_at_first_close_deg": first_close_yaw, "judged_steps": len(judged),
               "branches": counts, "router_flag": sum(s["labels"]["flag"] for s in judged),
               "task": scene.task_check(), "wall_seconds": round(time.perf_counter() - t_start, 1),
               "step_ms_mean": round(1000 * float(np.mean(step_s)), 0) if step_s else None,
               "gate": None if gate is None else {"judged": len(gate_states), "score_mean": float(np.mean([g["score"] for g in gate_states])) if gate_states else None,
                                                  "score_max": float(np.max([g["score"] for g in gate_states])) if gate_states else None,
                                                  "in_scope_steps": sum(g["in_scope"] for g in gate_states),
                                                  "above_threshold": sum(g["above_threshold"] for g in gate_states),
                                                  "rejected_applied": counts["gate_reject"], "would_reject_in_shadow": counts["shadow_would_reject"],
                                                  "rejections_overridden": counts["gate_reject_overridden"],
                                                  "hand_over": {"max_plans_in_row": max_plans_in_row, "cooldown_steps": cooldown_steps},
                                                  "first_reject_step": next((s["step"] for s in states if s.get("gate", {}).get("intervene")), None),
                                                  "first_hand_over_step": plans[0]["step"] if plans else None,
                                                  "network_ms_mean": round(1000 * float(np.mean([g["seconds"] for g in gate_states])), 2) if gate_states else None},
               "policy": None if actor is None else actor.summary(),
               "world_model": None if not plans else {"plans": len(plans), "executed_steps": counts["world_model"],
                                                      "plan_seconds_mean": round(float(np.mean([p["plan_seconds"] for p in plans])), 3),
                                                      "start_goal_distance_mean": float(np.mean([p["start_goal_distance"] for p in plans])),
                                                      "after_block_goal_distance_mean": float(np.mean([p["after_block_goal_distance"] for p in plans
                                                                                                       if "after_block_goal_distance" in p])) if any(
                                                          "after_block_goal_distance" in p for p in plans) else None,
                                                      "closer_to_goal_after_block": sum(p.get("after_block_goal_distance", np.inf) < p["start_goal_distance"] for p in plans),
                                                      "clipped_values": sum(p["clipped_values"] for p in plans)}}
    out = {"id": rid, "spec": spec, "generated": stamp, "schema": SCHEMA, "scene": scene.kind, "episodes": spec["episodes"], "driver": "router",
           "mode": mode, "policy_note": "the router is asked at every step not committed to a world-model plan or an injection; the executed "
                                        "action's source is stored per step (router, world_model, injection:<name>, settle_*)",
           "router_model": getattr(router, "model_id", None), "question_wording": rm.qw.wording_record(rm.WORDING),
           "rule_margin": rm.margin_record("both"), "geometry": rl.geometry_record(), "yaw_option": yaw,
           "actor": None if actor is None else actor.settings,
           "gate": gate.describe() if gate is not None else None, "world_model_branch": branch.settings if (branch is not None and mode == "adaptive") else None,
           "world_model_plans": plans, "goal": st.GOAL_TWO if scene.kind == "two" else ee.GOALS["tuned"], "actions": ee.ACTIONS,
           "stop_rules": {"max_steps": max_steps, "stall_steps": rl.STALL_STEPS, "finished_patience": rl.FINISHED_PATIENCE},
           "mapping": {"cm_per_unit": cm_per_unit, "action_meaning": cl.ACTION_MEANING}, "extra": extra or {}, "summary": summary, "states": states}
    try:
        _, meta = lv.label_rollout(out)
        summary["outcome_class"] = meta["outcome_class"]
    except Exception as exc:  # the post-hoc labels are a report, never a reason to lose a run
        summary["outcome_class"] = f"labels failed: {exc!r}"
    log("\n--- summary ---")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    (run_dir / f"{rid}.json").write_text(json.dumps(out, indent=1, default=_jsonable))
    (run_dir / "summary.json").write_text(json.dumps({"id": rid, "mode": mode, "spec": spec, **summary, "extra": extra or {}}, indent=1, default=_jsonable))
    log(f"\nwrote {len(states)} states to {run_dir / (rid + '.json')} in {summary['wall_seconds']} s")
    log_file.close()
    dec_file.close()
    partial.unlink(missing_ok=True)
    return out
