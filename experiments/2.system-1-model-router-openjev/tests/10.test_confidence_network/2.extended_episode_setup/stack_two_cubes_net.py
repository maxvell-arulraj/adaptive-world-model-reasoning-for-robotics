#!/usr/bin/env python3
"""Test 10, setup 2: two cubes stacked on one target, with the confidence network judging every router answer.

Same loop as tests/9.test_closed_loop/2.extended_episode_setup/stack_two_cubes.py (two-cube env, cube 1 on
the target area then cube 2 on top of cube 1, the cube to handle chosen by code, clearance lifts and centred
descents kept), with the policies of setup 1 of this test: rules, openjev (shadow mode with --run) and
openjev_net (escalation to the rule policy as the stand-in for the computed path, yaw head applied while the
empty gripper moves toward the cube to handle). The features of the network are built from the perception
dict of the cube to handle, the same dict that fills the situation text.

Writes runs/<timestamp>_episodes-<a>-<b>_<policy>/ with the JSON, the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 2.extended_episode_setup/stack_two_cubes_net.py --policy openjev_net \
        --episode 99 --cube2-episode 100 --run <training run folder>        (from the test 10 folder)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
TEST9 = HERE.parents[1] / "9.test_closed_loop"
STAGE8 = HERE.parents[1] / "8.test_episode_replay"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TEST9 / "2.extended_episode_setup"))
sys.path.insert(0, str(TEST9 / "1.classic_episode_setup"))
sys.path.insert(0, str(STAGE8))
sys.path.insert(0, str(HERE.parents[2]))
from check_simulator import DATASET, load_episode, sim_row  # noqa: E402
from closed_loop import ACTION_MEANING, CM_PER_UNIT, FINISHED, decode_movement, to_action  # noqa: E402
from episode_to_perception import CAMERA_FRONT_PIXELS, CONVENTIONS  # noqa: E402
from extract_episode import ACTIONS, HIGH_CM, STEP_SIZES, finger_state  # noqa: E402
from net_policy import YAW_ACTIONS, NetPolicy, geometric_yaw, net_summary, records_path, router_labels  # noqa: E402
from stack_two_cubes import (CENTRE_GAIN_PER_STEP, CLEAR_HEIGHT_CM, CLEAR_STEP_CM, CUBE_SIDE_M, DESCRIPTIONS_TWO, GOAL_TWO,  # noqa: E402
                             Q_FLAT_TWO, STACK_AT_TARGET_XY_M, STACK_TOL_XY_M, STACK_TOL_Z_M, STRADDLE_M, carry_offset, clearance,
                             current_cube, make_env2, perceive, placement, router_view_2, set_state2, summarize)
from test_episode_replay import MOVE_ACTIONS, movement_request, score_movement  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="openjev_net", choices=["openjev_net", "openjev", "rules"])
    parser.add_argument("--episode", type=int, default=99, help="episode of the arm, cube 1 and the target")
    parser.add_argument("--cube2-episode", type=int, default=100, help="episode whose first cube position gives cube 2")
    parser.add_argument("--run", type=Path, default=None, help="training run folder of experiment 5 (required for openjev_net; shadow mode for openjev)")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--tag", default=None, help="suffix appended to the run folder name, for example the network round")
    parser.add_argument("--yaw", default="none", choices=["none", "geometric"], help="yaw command of the rules and openjev policies")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stall-steps", type=int, default=12)
    parser.add_argument("--finished-patience", type=int, default=3)
    parser.add_argument("--cm-per-unit", type=float, default=CM_PER_UNIT)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()
    if args.policy == "openjev_net" and args.run is None:
        parser.error("--run is required for the openjev_net policy")

    def records_of(ep: int) -> list[dict]:
        return [r for r in json.loads(records_path(ep).read_text())["records"] if r["in_scope"]]

    expert1, expert2 = records_of(args.episode), records_of(args.cube2_episode)
    e1 = load_episode(args.dataset, args.episode, 0, max(r["step"] for r in expert1), with_pixels=False)
    e2 = load_episode(args.dataset, args.cube2_episode, 0, max(r["step"] for r in expert2), with_pixels=False)
    max_steps = args.max_steps or 3 * (len(e1["action"]) + len(e2["action"]) - 2)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_episodes-{args.episode}-{args.cube2_episode}_{args.policy}" + ("_yaw" if args.yaw == "geometric" and args.policy != "openjev_net" else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = args.out_dir / run_name
    img_dir = out_dir / "images"
    (img_dir if not args.no_images else out_dir).mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / f"{run_name}.log").open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Test 10 closed loop with two cubes, policy {args.policy}, arm / cube 1 / target from episode {args.episode}, cube 2 from episode "
        f"{args.cube2_episode}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"mapping as test 9 setup 2 ({args.cm_per_unit} cm per unit; clearance below {CLEAR_HEIGHT_CM} cm, straddle {100 * STRADDLE_M:g} cm, step {CLEAR_STEP_CM} cm; "
        f"centred descent at most {CENTRE_GAIN_PER_STEP} per step; cube 2 on the target within {100 * STACK_AT_TARGET_XY_M:g} cm of the stack); "
        f"stop at {max_steps} steps, after {args.stall_steps} unchanged steps, or after {args.finished_patience} 'finished' answers")
    net = None
    if args.run is not None and args.policy != "rules":
        net = NetPolicy(args.run, args.threshold)
        log(f"network: {args.run} (best epoch {net.predictor.config.get('best_epoch', '?')}), threshold {net.threshold}, "
            f"{'applied' if args.policy == 'openjev_net' else 'shadow mode'}; yaw head on {sorted(YAW_ACTIONS)}")
    log(f"goal: {GOAL_TWO}")

    engine = None
    if args.policy != "rules":
        import ask_openjev

        kwargs = {"model": args.model} if args.model else {}
        engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode=args.execution_mode, **kwargs)
        engine.model.branch_microbatch_size = args.microbatch
        log(f"engine loaded in {load_s:.1f} s, execution {engine.execution_mode}, microbatch {args.microbatch}")

    def predict(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        res = engine.predict(body)
        return res, time.perf_counter() - t0

    def rules_decision(view: dict) -> dict:
        out = {"next_action": {"choice": view["phase"], "p": 1.0, "probabilities": None, "seconds": 0.0, "tokens": 0},
               "movement_answers": None, "movement_seconds": 0.0, "move": None}
        m = view["expected_move"]
        if view["phase"] in MOVE_ACTIONS and m is not None and m["axes"] is not None:
            out["move"] = {"axes": m["axes"], "signs": m["signs"], "steps_cm": m["steps_cm"]}
        return out

    def decide(view: dict) -> dict:
        if engine is None:
            return rules_decision(view)
        out = {"next_action": None, "movement_answers": None, "movement_seconds": 0.0, "move": None}
        res, dt = predict({"state": view["state_text"], "questions": {"q": Q_FLAT_TWO}})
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

    env = make_env2()
    set_state2(env, e1, e2)
    frame = env.render()

    def observe():
        row, c1, c2 = perceive(env)
        place = placement(c1, c2)
        fingers = finger_state(c1["gripper"], c1["cube_rel_gripper"]["state"] == "in_gripper" or c2["cube_rel_gripper"]["state"] == "in_gripper")
        k = current_cube(fingers, c1, c2, place)
        rec, other = (c1, c2) if k == 1 else (c2, c1)
        if fingers == "holding":
            carry_offset(rec)
        return row, c1, c2, place, k, router_view_2(fingers, k, rec, other, place)

    if engine is not None:
        view0 = observe()[5]
        for _ in range(3):
            decide(view0)
        log("warm-up done")

    states: list[dict] = []
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    first_close_yaw = None
    log("\n" + "=" * 120 + "\nper step: cube, fingers, rule label | answer p (ms) | move | network p(wrong) yaw [ESCALATED] | OGBench action | realized move (cm), closure, contact\n" + "=" * 120)
    t = 0
    while True:
        row, c1, c2, place, k, view = observe()
        rec, other = (c1, c2) if k == 1 else (c2, c1)
        entry = {"step": t, "time": float(env._data.time), "success": bool(env._success), **rec,
                 "cubes": {"1": c1, "2": c2}, "current_cube": k, "router": view, "timing": {}}
        if not args.no_images:
            from PIL import Image

            path = img_dir / f"step_{t:04d}.png"
            Image.fromarray(frame).save(path)
            entry["image"] = path.relative_to(out_dir).as_posix()
            entry["image_uri"] = path.resolve().as_uri()
        if t == 0:
            log("  state:\n" + "\n".join("  | " + ln for ln in view["state_text"].splitlines()))
        if view["phase"] == FINISHED:
            stop = "finished"
        elif t >= max_steps:
            stop = "step_cap"
        elif view["situation"] == previous_text:
            stalled += 1
            if stalled >= args.stall_steps:
                stop = "stalled"
        else:
            stalled = 0
        previous_text = view["situation"]
        if stop is not None:
            states.append(entry)
            log(f"[step {t}] cube {k} {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break
        if view["fingers"] == "closing" and first_close_yaw is None:
            first_close_yaw = view["yaw_rel_sym_deg"]

        t0 = time.perf_counter()
        d = decide(view)
        choice = d["next_action"]["choice"]
        view["next_action"], view["movement_answers"], view["move"] = d["next_action"], d["movement_answers"], d["move"]
        view["movement_score"] = None
        if engine is not None and choice == view["phase"] and d["movement_answers"] is not None and view["expected_move"] is not None:
            view["movement_score"] = score_movement({kk: {"choice": v["choice"]} for kk, v in d["movement_answers"].items()}, view["expected_move"])
        judgement, escalated = None, False
        if net is not None:
            judgement = net.judge(rec, view["fingers"], d["next_action"], d["movement_answers"])
            judgement["router_labels"] = router_labels(choice, view["phase"], view["movement_score"])
            judgement["router_wrong"] = judgement["router_labels"]["flag"]
            escalated = args.policy == "openjev_net" and judgement["escalate"]
            entry["network"] = judgement
        if escalated:
            applied = rules_decision(view)
            applied_choice, applied_move, source = applied["next_action"]["choice"], applied["move"], "rules (stand-in for the computed path)"
        else:
            applied_choice, applied_move, source = choice, d["move"], args.policy
        lift_first = clearance(applied_choice, applied_move, view["fingers"], rec, other)
        centred = None
        if lift_first:
            action = to_action("lift the cube", {"axes": "Z", "signs": {"Z": "+"}, "steps_cm": {"Z": 2}}, view["fingers"], args.cm_per_unit)
        else:
            action = to_action(applied_choice, applied_move, view["fingers"], args.cm_per_unit)
            if view["fingers"] == "closing" and applied_choice in MOVE_ACTIONS:
                action[4] = 1.0
            if applied_choice in ("lower the gripper onto the cube", "lower the cube onto the target") and applied_move is not None:
                key = "cube_rel_gripper" if applied_choice == "lower the gripper onto the cube" else "target_rel_gripper"
                dx, dy = rec[key]["delta_xyz"][:2]
                centred = [max(-CENTRE_GAIN_PER_STEP, min(CENTRE_GAIN_PER_STEP, 100 * v / args.cm_per_unit)) for v in (dx, dy)]
                action[0], action[1] = round(centred[0], 4), round(centred[1], 4)
        if applied_choice in YAW_ACTIONS and not lift_first:
            if args.policy == "openjev_net":
                action[3] = round(geometric_yaw(rec) if escalated else judgement["yaw"], 4)
            elif args.yaw == "geometric":
                action[3] = round(geometric_yaw(rec), 4)
        finished_answers = finished_answers + 1 if applied_choice == FINISHED else 0
        entry["action"] = {"values": action, "meaning": ACTION_MEANING, "source": source, "escalated": escalated, "applied_choice": applied_choice,
                           "clearance": lift_first, "centred_descent": centred is not None and any(abs(v) > 0 for v in centred)}
        before = np.asarray(row["proprio_effector_pos"], dtype=float)
        t1 = time.perf_counter()
        frame, _, _, _, _ = env.step(np.array(action))
        t_sim = time.perf_counter() - t1
        after_row = sim_row(env)
        after = np.asarray(after_row["proprio_effector_pos"], dtype=float)
        realized = {"effector_delta_cm": [round(100 * float(v), 2) for v in (after - before)],
                    "closure_after": round(float(np.asarray(after_row["proprio_gripper_opening"]).reshape(-1)[0]), 3),
                    "contact_after": round(float(np.asarray(after_row["proprio_gripper_contact"]).reshape(-1)[0]), 3)}
        entry["realized"] = realized
        entry["timing"] = {"next_action_seconds": d["next_action"]["seconds"], "movement_seconds": d["movement_seconds"],
                           "network_seconds": judgement["seconds"] if judgement else 0.0, "simulator_seconds": t_sim,
                           "step_seconds": time.perf_counter() - t0}
        states.append(entry)

        ok = "OK   " if choice == view["phase"] else "WRONG"
        move_txt = "-" if d["move"] is None else d["move"]["axes"] + " " + " ".join(f"{ax}{d['move']['signs'][ax]}{d['move']['steps_cm'][ax]}" for ax in d["move"]["signs"])
        score = view["movement_score"]
        score_txt = "" if score is None else (" move OK" if score["all_right"] else " move WRONG")
        clear_txt = " [clearance lift]" if lift_first else (" [centred]" if centred and any(abs(v) > 0.005 for v in centred) else "")
        net_txt = "" if judgement is None else f" | net p={judgement['p_wrong']:.2f} yaw={judgement['yaw']:+.2f}" + (" ESCALATED" if escalated else "")
        log(f"[step {t:>3}] cube {k} {view['fingers']:<12} {view['phase']:<32} yaw {view['yaw_rel_sym_deg']:+6.1f} | {ok} {choice!r} p={d['next_action']['p']:.2f} "
            f"({1000 * d['next_action']['seconds']:.0f}+{1000 * d['movement_seconds']:.0f} ms) | {move_txt:<14}{score_txt}{clear_txt}{net_txt} | a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
        if finished_answers >= args.finished_patience:
            stop = "router_finished"
            log(f"  stop ({stop}): {finished_answers} 'finished' answers in a row while the rules say {view['phase']!r}")
            break
        t += 1

    summary = summarize(states, e1, e2, expert1, expert2, stop)
    summary["network"] = net_summary(states, first_close_yaw) if net is not None else {"yaw_offset_at_first_close_deg": first_close_yaw,
                                                                                         "grasp_attempts": net_summary(states, first_close_yaw)["grasp_attempts"]}
    log("\n--- summary ---")
    for key, value in summary.items():
        log(f"  {key}: {value}")
    out = {
        "source": {"dataset": str(args.dataset), "episode_arm_cube1_target": args.episode, "episode_cube2": args.cube2_episode},
        "policy": args.policy, "network_run": str(args.run) if args.run else None, "threshold": net.threshold if net else None, "yaw_option": args.yaw,
        "generated": stamp, "goal": GOAL_TWO, "actions": ACTIONS, "descriptions": DESCRIPTIONS_TWO,
        "step_sizes_cm": STEP_SIZES, "high_cm": HIGH_CM,
        "mapping": {"cm_per_unit": args.cm_per_unit, "clearance": {"below_cm": CLEAR_HEIGHT_CM, "straddle_m": STRADDLE_M, "step_cm": CLEAR_STEP_CM},
                    "centred_descent_max_action": CENTRE_GAIN_PER_STEP, "action_meaning": ACTION_MEANING, "yaw_actions": sorted(YAW_ACTIONS)},
        "stack": {"cube_side_m": CUBE_SIDE_M, "tolerance_xy_m": STACK_TOL_XY_M, "tolerance_z_m": STACK_TOL_Z_M, "at_target_xy_m": STACK_AT_TARGET_XY_M},
        "stop_rules": {"max_steps": max_steps, "stall_steps": args.stall_steps, "finished_patience": args.finished_patience},
        "summary": summary, "blocks": [0, 1], "camera": CAMERA_FRONT_PIXELS, "conventions": CONVENTIONS,
        "expert_cube_1": [{"step": i, "effector_xyz": e1["proprio_effector_pos"][i].tolist(), "cube_xyz": e1["privileged_block_0_pos"][i].tolist(),
                           "action": e1["action"][i].tolist(), "phase": expert1[i]["phase"]} for i in range(len(e1["action"]))],
        "states": states,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {out_dir / (run_name + '.json')}")
    log_file.close()


if __name__ == "__main__":
    main()
