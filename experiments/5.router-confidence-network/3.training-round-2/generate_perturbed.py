#!/usr/bin/env python3
"""Perturbed replays for the second training round: failed grasps, opening traps and dropped cubes.

The expert episodes never show a failed grasp, so the replay data of round 1 holds none of the states where
the router failed in the closed loop of test 9. This script generates them in the simulator. From the stored
first state of a dataset episode, the test 8 rules drive the loop (phase label and expected move, the rule
policy of test 9 setup 1), and a plan of perturbations is injected on the way:

  early_close     at the first state where the rules say "lower the gripper onto the cube" with the cube 1.2 to
                  2.5 cm below the gripper reference: one step of a sideways push (about 1 cm, random direction),
                  then six steps of "close". The fingers shut on nothing or push the cube away (the first failure
                  of test 9), the state reads closed_empty, then opening (the trap), then the rules re-approach.
  offcentre_close at the first state where the rules say "close the gripper on the cube": one step of a sideways
                  push (about 1.5 cm), then six steps of "close".
  drop            while the cube is carried high toward the target: three steps of "open" at a random step. The
                  cube falls, the state reads an empty gripper away from a cube that may be tilted, and the rules
                  pick it up again.

At every visited state the router (OpenJev-4B, flat question then the movement questions, the test 8 texts) is
asked and its answers are recorded and scored against the rules, exactly as in a stage 8 replay, but the
action applied is the rules' (or the injection's). The router never drives, so a run cannot loop on its own
mistakes, and every state is one the rules know how to label.

Writes runs/<timestamp>_episode-<id>_seed-<s>/ with the JSON (one entry per visited state: perception dict,
router view and answers, labels, action and its source, perturbation tag) and the log.

    MUJOCO_GL=egl <test 9 venv>/bin/python 3.training-round-2/generate_perturbed.py --episodes 0 3 6 --plans early_close,drop offcentre_close,drop
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
NET_DIR = HERE.parent
ROOT = NET_DIR.parents[1]
EXP = ROOT / "experiments" / "2.system-1-model-router-openjev"
STAGE8 = EXP / "tests" / "8.test_episode_replay"
SETUP1 = EXP / "tests" / "9.test_closed_loop" / "1.classic_episode_setup"
for p in (NET_DIR, SETUP1, STAGE8, EXP):
    sys.path.insert(0, str(p))
import confidence_net as cn  # noqa: E402
from check_simulator import DATASET, load_episode, make_env, set_state, sim_row  # noqa: E402
from closed_loop import ACTION_MEANING, CM_PER_UNIT, FINISHED, GRIP_EMPTY, decode_movement, router_view, to_action  # noqa: E402
from episode_to_perception import build_state  # noqa: E402
from extract_episode import ACTIONS, GOALS, STEP_SIZES  # noqa: E402
from test_episode_replay import MOVE_ACTIONS, Q_FLAT, movement_request, score_movement  # noqa: E402

PERTURBATIONS = ("early_close", "offcentre_close", "drop")
EARLY_CLOSE_DZ_M = (-0.025, -0.012)   # cube this far below the gripper reference: close too early
PUSH_EARLY, PUSH_OFFCENTRE = 0.5, 0.7  # sideways action for one step (about 1 cm and 1.5 cm realized)
CLOSE_STEPS, DROP_STEPS = 6, 3
DROP_PROBABILITY = 0.3                 # per eligible step (holding, high, on the way to the target)


def records_path(episode: int) -> Path:
    for folder in (STAGE8, STAGE8 / "holdout", NET_DIR / "1.dataset" / "records"):
        p = folder / f"episode-{episode}_steps.json"
        if p.exists():
            return p
    raise FileNotFoundError(f"no records for episode {episode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--plans", nargs="+", default=["early_close,drop", "offcentre_close,drop"],
                        help="comma-separated perturbation plans; the episode at position k of --episodes uses plan k modulo the number of plans")
    parser.add_argument("--seed", type=int, default=0, help="seed of the push directions and drop timing (combined with the episode id)")
    parser.add_argument("--no-router", action="store_true", help="rules only, no model: a dry run of the loop")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--stall-steps", type=int, default=12)
    parser.add_argument("--cm-per-unit", type=float, default=CM_PER_UNIT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()
    plans = [[name for name in plan.split(",") if name] for plan in args.plans]
    for plan in plans:
        for name in plan:
            if name not in PERTURBATIONS:
                parser.error(f"unknown perturbation {name!r}; choose from {PERTURBATIONS}")

    engine = None
    if not args.no_router:
        import ask_openjev

        kwargs = {"model": args.model} if args.model else {}
        engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode=args.execution_mode, **kwargs)
        engine.model.branch_microbatch_size = args.microbatch
        print(f"engine loaded in {load_s:.1f} s")

    def predict(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        res = engine.predict(body)
        return res, time.perf_counter() - t0

    def ask_router(view: dict) -> dict:
        out = {"next_action": None, "movement_answers": None, "movement_seconds": 0.0, "move": None}
        if engine is None:
            return out
        res, dt = predict({"state": view["state_text"], "questions": {"q": Q_FLAT}})
        a = res["answers"]["q"]
        out["next_action"] = {"choice": a["choice"], "p": round(a["probabilities"][a["choice"]], 4),
                              "probabilities": {k: round(v, 4) for k, v in a["probabilities"].items()},
                              "seconds": dt, "tokens": res["usage"]["executed_input_tokens"]}
        if a["choice"] in MOVE_ACTIONS:
            body, _ = movement_request(a["choice"], view)
            if body is not None:
                res2, dt2 = predict(body)
                out["movement_seconds"] = dt2
                out["movement_answers"] = {k: {"choice": v["choice"], "probabilities": {kk: round(vv, 4) for kk, vv in v["probabilities"].items()}}
                                           for k, v in res2["answers"].items()}
                out["move"] = decode_movement(a["choice"], res2["answers"])
        return out

    def rules_action(view: dict) -> list[float]:
        m = view["expected_move"]
        move = {"axes": m["axes"], "signs": m["signs"], "steps_cm": m["steps_cm"]} if view["phase"] in MOVE_ACTIONS and m and m["axes"] else None
        return to_action(view["phase"], move, view["fingers"], args.cm_per_unit)

    env = make_env()
    warmed = False
    for index, episode in enumerate(args.episodes):
        plan = plans[index % len(plans)]
        rng = np.random.default_rng(1000 * args.seed + episode)
        expert_records = [r for r in json.loads(records_path(episode).read_text())["records"] if r["in_scope"]]
        data = load_episode(args.dataset, episode, 0, max(r["step"] for r in expert_records), with_pixels=False)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = f"{stamp}_episode-{episode}_seed-{args.seed}"
        out_dir = args.out_dir / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = (out_dir / f"{run_name}.log").open("w")

        def log(line=""):
            print(line)
            log_file.write(line + "\n")
            log_file.flush()

        log(f"Perturbed replay, episode {episode}, plan {plan}, seed {args.seed}, router {'off' if engine is None else 'on'}, "
            f"{datetime.datetime.now().isoformat(timespec='seconds')}")
        log(f"args: {vars(args)}")
        set_state(env, data, 0)
        if engine is not None and not warmed:
            view0 = router_view(build_state(sim_row(env), [0]))
            for _ in range(3):
                ask_router(view0)
            warmed = True
            log("warm-up done")

        pending = list(plan)
        injection = None          # {"name", "actions": remaining list of actions, "started": step}
        injections: list[dict] = []
        states: list[dict] = []
        stop, stalled, previous_text, t = None, 0, None, 0
        log("\n" + "=" * 120 + "\nper step: fingers, rule label | router answer p | move | labels | action source | realized move (cm), closure, contact\n" + "=" * 120)
        while True:
            row = sim_row(env)
            state = build_state(row, [0])
            view = router_view(state)
            entry = {"step": t, "time": float(env._data.time), "success": bool(env._success), **state, "router": view, "timing": {}}
            if view["phase"] == FINISHED:
                stop = "finished"
            elif t >= args.max_steps:
                stop = "step_cap"
            elif injection is None and view["situation"] == previous_text:
                stalled += 1
                if stalled >= args.stall_steps:
                    stop = "stalled"
            else:
                stalled = 0
            previous_text = view["situation"]
            if stop is not None:
                states.append(entry)
                log(f"[step {t}] {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
                break

            # the router is asked and scored, the rules (or the injection) act
            t0 = time.perf_counter()
            d = ask_router(view)
            view["next_action"], view["movement_answers"], view["move"], view["movement_score"] = d["next_action"], d["movement_answers"], d["move"], None
            labels = None
            if d["next_action"] is not None:
                choice = d["next_action"]["choice"]
                if choice == view["phase"] and d["movement_answers"] is not None and view["expected_move"] is not None:
                    view["movement_score"] = score_movement({k: {"choice": v["choice"]} for k, v in d["movement_answers"].items()}, view["expected_move"])
                labels = cn.labels_from_score(choice == view["phase"], view["movement_score"])
            entry["labels"] = labels

            # start an injection when its trigger is met
            if injection is None and pending:
                name = pending[0]
                dz = state["cube_rel_gripper"]["delta_xyz"][2]
                if name == "early_close" and view["phase"] == "lower the gripper onto the cube" and EARLY_CLOSE_DZ_M[0] <= dz <= EARLY_CLOSE_DZ_M[1]:
                    angle = rng.uniform(0, 2 * math.pi)
                    push = [round(PUSH_EARLY * math.cos(angle), 4), round(PUSH_EARLY * math.sin(angle), 4), 0.0, 0.0, GRIP_EMPTY]
                    injection = {"name": name, "actions": [push] + [[0.0, 0.0, 0.0, 0.0, 1.0]] * CLOSE_STEPS, "started": t,
                                 "details": {"dz_cm": round(100 * dz, 2), "push_angle_deg": round(math.degrees(angle), 1), "yaw_rel_sym_deg": view["yaw_rel_sym_deg"]}}
                elif name == "offcentre_close" and view["phase"] == "close the gripper on the cube" and view["fingers"] == "open":
                    angle = rng.uniform(0, 2 * math.pi)
                    push = [round(PUSH_OFFCENTRE * math.cos(angle), 4), round(PUSH_OFFCENTRE * math.sin(angle), 4), 0.0, 0.0, GRIP_EMPTY]
                    injection = {"name": name, "actions": [push] + [[0.0, 0.0, 0.0, 0.0, 1.0]] * CLOSE_STEPS, "started": t,
                                 "details": {"push_angle_deg": round(math.degrees(angle), 1), "yaw_rel_sym_deg": view["yaw_rel_sym_deg"]}}
                elif name == "drop" and view["fingers"] == "holding" and view["phase"] == "move above the target" and rng.random() < DROP_PROBABILITY:
                    injection = {"name": name, "actions": [[0.0, 0.0, 0.0, 0.0, -1.0]] * DROP_STEPS, "started": t,
                                 "details": {"gripper_height_cm": view["gripper_height_cm"], "target_rel_gripper_cm": view["target_rel_gripper_cm"]}}
                if injection is not None:
                    pending.pop(0)
                    injections.append({"name": injection["name"], "step": t, **injection["details"]})
                    log(f"  >>> injection {injection['name']} starts at step {t}: {injection['details']}")

            if injection is not None:
                action, source = injection["actions"].pop(0), injection["name"]
                if not injection["actions"]:
                    injection = None
            else:
                action, source = rules_action(view), "rules"
            entry["action"] = {"values": action, "meaning": ACTION_MEANING, "source": source}
            entry["perturbation"] = source if source != "rules" else None
            before = np.asarray(row["proprio_effector_pos"], dtype=float)
            env.step(np.array(action))
            after_row = sim_row(env)
            after = np.asarray(after_row["proprio_effector_pos"], dtype=float)
            realized = {"effector_delta_cm": [round(100 * float(v), 2) for v in (after - before)],
                        "closure_after": round(float(np.asarray(after_row["proprio_gripper_opening"]).reshape(-1)[0]), 3),
                        "contact_after": round(float(np.asarray(after_row["proprio_gripper_contact"]).reshape(-1)[0]), 3)}
            entry["realized"] = realized
            entry["timing"] = {"next_action_seconds": d["next_action"]["seconds"] if d["next_action"] else 0.0, "movement_seconds": d["movement_seconds"],
                               "step_seconds": time.perf_counter() - t0}
            states.append(entry)
            if d["next_action"] is not None:
                ok = "OK   " if d["next_action"]["choice"] == view["phase"] else "WRONG"
                ans = f"{ok} {d['next_action']['choice']!r} p={d['next_action']['p']:.2f}"
                lab = " ".join(k for k in ("na_wrong", "axes_wrong", "sign_wrong", "overshoot", "short") if labels[k]) or "-"
            else:
                ans, lab = "(router off)", "-"
            move_txt = "-" if d["move"] is None else d["move"]["axes"] + " " + " ".join(f"{ax}{d['move']['signs'][ax]}{d['move']['steps_cm'][ax]}" for ax in d["move"]["signs"])
            log(f"[step {t:>3}] {view['fingers']:<12} {view['phase']:<32} | {ans} | {move_txt:<12} | {lab:<10} | {source:<15} a={action} | "
                f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
            t += 1

        judged = [s for s in states if s.get("labels")]
        attempts, previous = 0, None
        for s in states:
            f = s["router"]["fingers"]
            if f == "closing" and previous not in ("closing", "holding"):
                attempts += 1
            previous = f
        fingers_count = {f: sum(s["router"]["fingers"] == f for s in states) for f in cn.FINGER_STATES}
        summary = {"stop_reason": stop, "task_finished": states[-1]["router"]["phase"] == FINISHED, "steps": len(states) - 1,
                   "expert_steps": len(data["action"]) - 1, "injections": injections, "plan_left": pending, "grasp_attempts": attempts,
                   "fingers_count": fingers_count, "judged_steps": len(judged),
                   "router_flag": sum(s["labels"]["flag"] for s in judged), "router_na_wrong": sum(s["labels"]["na_wrong"] for s in judged),
                   "router_short": sum(s["labels"]["short"] for s in judged),
                   "final_cube_to_target_cm": round(100 * states[-1]["target_rel_cube"]["distance"], 2)}
        log("\n--- summary ---")
        for k, v in summary.items():
            log(f"  {k}: {v}")
        out = {"source": {"dataset": str(args.dataset), "episode": episode, "records": str(records_path(episode))},
               "policy": "rules with injected perturbations", "plan": plan, "seed": args.seed, "router": engine is not None,
               "generated": stamp, "goal": GOALS["tuned"], "actions": ACTIONS, "step_sizes_cm": STEP_SIZES,
               "mapping": {"cm_per_unit": args.cm_per_unit, "action_meaning": ACTION_MEANING},
               "perturbations": {"early_close_dz_m": EARLY_CLOSE_DZ_M, "push_early": PUSH_EARLY, "push_offcentre": PUSH_OFFCENTRE,
                                 "close_steps": CLOSE_STEPS, "drop_steps": DROP_STEPS, "drop_probability": DROP_PROBABILITY},
               "summary": summary, "states": states}
        (out_dir / f"{run_name}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        log(f"\nwrote {len(states)} states to {out_dir / (run_name + '.json')}")
        log_file.close()


if __name__ == "__main__":
    main()
