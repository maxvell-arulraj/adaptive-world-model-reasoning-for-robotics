#!/usr/bin/env python3
"""Test 10, setup 1: the closed loop of test 9 with the confidence network judging every router answer.

Same loop as tests/9.test_closed_loop/1.classic_episode_setup/closed_loop.py (simulator reset to the stored
first state of a dataset episode, perception dict, test 8 rules and text, OpenJev answers, action mapping,
stop rules), with a third policy:

  rules        the test 8 rules drive the loop (no model), as in test 9
  openjev      the router drives the loop, as in test 9; with --run the network judges every answer in
               shadow mode (logged, never applied)
  openjev_net  the router answers, the network judges: at or above the threshold the rule policy stands in
               for the computed path (not implemented yet); otherwise the router's answer is applied with the
               yaw head in the yaw slot while the empty gripper moves toward the cube

--yaw geometric adds the geometric yaw target to the rules and openjev policies on the same actions, to
separate the effect of a yaw command from the effect of the flag.

Writes runs/<timestamp>_episode-<id>_<policy>/ with the JSON (one entry per visited state, with the network's
judgement and the action's source), the log and the frames.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python 1.classic_episode_setup/closed_loop_net.py --policy openjev_net \
        --episode 99 --run ../../../5.router-confidence-network/2.training-round-1/runs/<run>        (from the test 10 folder)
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
sys.path.insert(0, str(TEST9 / "1.classic_episode_setup"))
sys.path.insert(0, str(STAGE8))
sys.path.insert(0, str(HERE.parents[2]))
from check_simulator import DATASET, load_episode, make_env, set_state, sim_row  # noqa: E402
from closed_loop import (ACTION_MEANING, CM_PER_UNIT, FINISHED, GRIP_CARRY, GRIP_CLOSE, GRIP_EMPTY, GRIP_OPEN,  # noqa: E402
                         decode_movement, router_view, summarize, to_action)
from episode_to_perception import CAMERA_FRONT_PIXELS, CONVENTIONS, build_state  # noqa: E402
from extract_episode import ACTIONS, GOALS, HIGH_CM, STEP_SIZES  # noqa: E402
from net_policy import YAW_ACTIONS, NetPolicy, geometric_yaw, net_summary, records_path, router_labels  # noqa: E402
from test_episode_replay import MOVE_ACTIONS, Q_FLAT, movement_request, score_movement  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="openjev_net", choices=["openjev_net", "openjev", "rules"])
    parser.add_argument("--episode", type=int, default=99)
    parser.add_argument("--run", type=Path, default=None, help="training run folder of experiment 5 (required for openjev_net; shadow mode for openjev)")
    parser.add_argument("--threshold", type=float, default=None, help="escalation threshold (default: the run's, 0.5)")
    parser.add_argument("--tag", default=None, help="suffix appended to the run folder name, for example the network round")
    parser.add_argument("--yaw", default="none", choices=["none", "geometric"], help="yaw command of the rules and openjev policies")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--records", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stall-steps", type=int, default=12)
    parser.add_argument("--finished-patience", type=int, default=3)
    parser.add_argument("--cm-per-unit", type=float, default=CM_PER_UNIT)
    parser.add_argument("--wording", default="tuned", choices=list(GOALS))
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()
    if args.policy == "openjev_net" and args.run is None:
        parser.error("--run is required for the openjev_net policy")

    rec_path = args.records or records_path(args.episode)
    expert_records = [r for r in json.loads(rec_path.read_text())["records"] if r["in_scope"]]
    last_step = max(r["step"] for r in expert_records)
    data = load_episode(args.dataset, args.episode, 0, last_step, with_pixels=not args.no_images)
    max_steps = args.max_steps or 3 * (len(data["action"]) - 1)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_episode-{args.episode}_{args.policy}" + ("_yaw" if args.yaw == "geometric" and args.policy != "openjev_net" else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = args.out_dir / run_name
    img_dir = out_dir / "images"
    (img_dir if not args.no_images else out_dir).mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / f"{run_name}.log").open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Test 10 closed loop, policy {args.policy}, episode {args.episode} (expert cycle: steps 0 to {last_step}), {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"action mapping: {args.cm_per_unit} cm per unit; gripper close {GRIP_CLOSE:+}, open {GRIP_OPEN:+}, carry {GRIP_CARRY:+}, empty move {GRIP_EMPTY:+}; "
        f"step ladder {STEP_SIZES} cm; stop at {max_steps} steps, after {args.stall_steps} unchanged steps, or after {args.finished_patience} 'finished' answers")
    net = None
    if args.run is not None and args.policy != "rules":
        net = NetPolicy(args.run, args.threshold)
        log(f"network: {args.run} (best epoch {net.predictor.config.get('best_epoch', '?')}), threshold {net.threshold}, "
            f"{'applied' if args.policy == 'openjev_net' else 'shadow mode'}; yaw head on {sorted(YAW_ACTIONS)}")
    log(f"goal: {GOALS[args.wording]}")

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

    env = make_env()
    set_state(env, data, 0)
    frame = env.render()
    if engine is not None:
        view0 = router_view(build_state(sim_row(env), [0]), args.wording)
        for _ in range(3):
            decide(view0)
        log("warm-up done")

    states: list[dict] = []
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    first_close_yaw = None
    log("\n" + "=" * 120 + "\nper step: fingers, rule label | answer p (ms) | move | network p(wrong) yaw [ESCALATED] | OGBench action | realized move (cm), closure, contact\n" + "=" * 120)
    t = 0
    while True:
        row = sim_row(env)
        state = build_state(row, [0])
        view = router_view(state, args.wording)
        entry = {"step": t, "time": float(env._data.time), "success": bool(env._success), **state, "router": view, "timing": {}}
        if not args.no_images:
            from PIL import Image

            path = img_dir / f"step_{t:04d}.png"
            Image.fromarray(frame).save(path)
            entry["image"] = path.relative_to(out_dir).as_posix()
            entry["image_uri"] = path.resolve().as_uri()
            if data["pixels"] is not None and t < len(data["pixels"]):
                xpath = img_dir / f"expert_step_{t:04d}.png"
                Image.fromarray(data["pixels"][t]).save(xpath)
                entry["expert_image"] = xpath.relative_to(out_dir).as_posix()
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
            log(f"[step {t}] {view['fingers']:<12} {view['phase']!r}: stop ({stop})")
            break
        if view["fingers"] == "closing" and first_close_yaw is None:
            first_close_yaw = view["yaw_rel_sym_deg"]

        # decision: router (or rules), then the network
        t0 = time.perf_counter()
        d = decide(view)
        choice = d["next_action"]["choice"]
        view["next_action"], view["movement_answers"], view["move"] = d["next_action"], d["movement_answers"], d["move"]
        view["movement_score"] = None
        if engine is not None and choice == view["phase"] and d["movement_answers"] is not None and view["expected_move"] is not None:
            view["movement_score"] = score_movement({k: {"choice": v["choice"]} for k, v in d["movement_answers"].items()}, view["expected_move"])
        judgement = None
        escalated = False
        if net is not None:
            judgement = net.judge(state, view["fingers"], d["next_action"], d["movement_answers"])
            judgement["router_wrong"] = router_labels(choice, view["phase"], view["movement_score"])["flag"]
            judgement["router_labels"] = router_labels(choice, view["phase"], view["movement_score"])
            escalated = args.policy == "openjev_net" and judgement["escalate"]
            entry["network"] = judgement
        if escalated:
            applied = rules_decision(view)
            applied_choice, applied_move, source = applied["next_action"]["choice"], applied["move"], "rules (stand-in for the computed path)"
        else:
            applied_choice, applied_move, source = choice, d["move"], args.policy
        action = to_action(applied_choice, applied_move, view["fingers"], args.cm_per_unit)
        if applied_choice in YAW_ACTIONS:
            if args.policy == "openjev_net":
                action[3] = round(geometric_yaw(state) if escalated else judgement["yaw"], 4)
            elif args.yaw == "geometric":
                action[3] = round(geometric_yaw(state), 4)
        finished_answers = finished_answers + 1 if applied_choice == FINISHED else 0
        entry["action"] = {"values": action, "meaning": ACTION_MEANING, "source": source, "escalated": escalated, "applied_choice": applied_choice}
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
        net_txt = "" if judgement is None else f" | net p={judgement['p_wrong']:.2f} yaw={judgement['yaw']:+.2f}" + (" ESCALATED" if escalated else "")
        log(f"[step {t:>3}] {view['fingers']:<12} {view['phase']:<32} yaw {view['yaw_rel_sym_deg']:+6.1f} | {ok} {choice!r} p={d['next_action']['p']:.2f} "
            f"({1000 * d['next_action']['seconds']:.0f}+{1000 * d['movement_seconds']:.0f} ms) | {move_txt:<14}{score_txt}{net_txt} | a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
        if finished_answers >= args.finished_patience:
            stop = "router_finished"
            log(f"  stop ({stop}): {finished_answers} 'finished' answers in a row while the rules say {view['phase']!r}")
            break
        t += 1

    summary = summarize(states, data, expert_records, stop)
    summary["network"] = net_summary(states, first_close_yaw) if net is not None else {"yaw_offset_at_first_close_deg": first_close_yaw,
                                                                                         "grasp_attempts": net_summary(states, first_close_yaw)["grasp_attempts"]}
    summary["final_yaw_offset_deg"] = states[-1]["router"]["yaw_rel_sym_deg"]
    log("\n--- summary ---")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    expert = [{"step": i, "effector_xyz": data["proprio_effector_pos"][i].tolist(), "cube_xyz": data["privileged_block_0_pos"][i].tolist(),
               "closure": float(np.asarray(data["proprio_gripper_opening"][i]).reshape(-1)[0]),
               "contact": float(np.asarray(data["proprio_gripper_contact"][i]).reshape(-1)[0]),
               "action": data["action"][i].tolist(), "phase": expert_records[i]["phase"] if i < len(expert_records) else None}
              for i in range(len(data["action"]))]
    out = {
        "source": {"dataset": str(args.dataset), "episode": args.episode, "expert_steps": [0, last_step], "records": str(rec_path)},
        "policy": args.policy, "network_run": str(args.run) if args.run else None, "threshold": net.threshold if net else None, "yaw_option": args.yaw,
        "generated": stamp, "wording": args.wording, "goal": GOALS[args.wording],
        "actions": ACTIONS, "step_sizes_cm": STEP_SIZES, "high_cm": HIGH_CM,
        "mapping": {"cm_per_unit": args.cm_per_unit, "gripper": {"close": GRIP_CLOSE, "open": GRIP_OPEN, "carry": GRIP_CARRY, "empty_move": GRIP_EMPTY},
                    "action_meaning": ACTION_MEANING, "yaw_actions": sorted(YAW_ACTIONS)},
        "stop_rules": {"max_steps": max_steps, "stall_steps": args.stall_steps, "finished_patience": args.finished_patience},
        "summary": summary, "blocks": [0], "camera": CAMERA_FRONT_PIXELS, "conventions": CONVENTIONS,
        "expert": expert, "states": states,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {out_dir / (run_name + '.json')}")
    log_file.close()


if __name__ == "__main__":
    main()
