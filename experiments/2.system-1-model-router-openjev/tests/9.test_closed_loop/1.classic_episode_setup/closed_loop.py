#!/usr/bin/env python3
"""Step 2 of the closed-loop test: the router drives the simulator, from the first state of a dataset episode.

The simulator is reset to the stored state of step 0 of the episode (cycle 1, as recorded by test 8). Then, at every
step: the simulator state is turned into the test 8 situation text (same perception code as the dataset JSON, same
finger and phase rules), the router answers the next-action question and, for a move, the movement questions
(axes, signs, step sizes), the answers are mapped to one OGBench action, the action is applied, and the new state
feeds the next step. The loop stops when the task is finished, when the router gives up, when nothing changes any
more, or at a step cap.

Two policies share the loop:

  openjev : OpenJev-4B (4-bit), flat nine options then the movement questions, as kept in test 8
  rules   : the test 8 rules themselves (phase label and expected move), without any model: the upper bound of the
            action mapping and of the stop rules, and a check of the loop before the model is involved

Action mapping (see the README): a step of s cm along an axis is the action component s / cm_per_unit, clipped to
[-1, 1] (2.1 cm per unit measured by check_simulator.py); "close" is +1 on the gripper channel, "open" and
"release" are -1, a move while holding keeps +1 (the squeeze), an empty move keeps -0.3 (the fingers stay open);
yaw is never commanded.

Writes runs/<timestamp>_episode-<id>_<policy>/ with the JSON (one entry per visited state: perception dict,
situation text, answers with probabilities, OGBench action, realized move), the log, and images/step_<t>.png
rendered with the dataset camera, plus the stored frame of the expert at the same step index.

    MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/closed_loop.py --policy rules      (from the test 9 folder)
    MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/closed_loop.py --policy openjev
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
STAGE8 = HERE.parents[1] / "8.test_episode_replay"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STAGE8))
from check_simulator import DATASET, load_episode, make_env, set_state, sim_row  # noqa: E402
from episode_to_perception import CAMERA_FRONT_PIXELS, CONVENTIONS, build_state  # noqa: E402
from extract_episode import (ACTIONS, GOALS, HIGH_CM, STEP_SIZES, cm, cm3, expected_move, finger_state,  # noqa: E402
                             phase_of, situation_text)
from test_episode_replay import GRIPPER_ACTIONS, MOVE_ACTIONS, Q_FLAT, VERTICAL_REF, movement_request, score_movement  # noqa: E402

FINISHED = "nothing, the task is finished"
CM_PER_UNIT = 2.1          # realized displacement per step for an action component of 1 (check_simulator.py, X and Y)
GRIP_CLOSE, GRIP_OPEN, GRIP_CARRY, GRIP_EMPTY = 1.0, -1.0, 1.0, -0.3
ACTION_MEANING = "[dx, dy, dz, dyaw, gripper(+close/-open)] world frame, OGBench cube-single action in [-1, 1]"


# ---------------------------------------------------------------------------------------------
# Router view of a simulator state (same rules as extract_episode.py)
# ---------------------------------------------------------------------------------------------
def router_view(state: dict, wording: str = "tuned") -> dict:
    """fingers, phase label, expected move, situation and state text of one perception dict."""
    g = state["gripper"]
    fingers = finger_state(g, state["cube_rel_gripper"]["state"] == "in_gripper")
    d_cube = cm3(state["cube_rel_gripper"]["delta_xyz"])
    d_target = cm3(state["target_rel_gripper"]["delta_xyz"])
    gz, cz = cm(g["position_xyz"][2]), cm(state["cube"]["position_xyz"][2])
    phase = phase_of(fingers, state)
    situation = situation_text(state, fingers, d_cube, d_target, gz, cz, wording)
    return {
        "fingers": fingers, "phase": phase, "transitional": fingers in ("closing", "opening"),
        "closure": round(g["closure"], 3), "contact": round(g["contact_raw"], 3), "command": g["command"],
        "gripper_height_cm": gz, "cube_height_cm": cz,
        "cube_rel_gripper_cm": d_cube, "target_rel_gripper_cm": d_target,
        "target_rel_cube_cm": cm3(state["target_rel_cube"]["delta_xyz"]), "at_target": state["target_rel_cube"]["at_target"],
        "yaw_rel_sym_deg": round(math.degrees(state["cube_rel_gripper"]["yaw_rel_sym"]), 1),
        "expected_move": expected_move(phase, d_cube, d_target, gz),
        "situation": situation,
        "state_text": f"Goal: {GOALS[wording]}\n\nCurrent situation: {situation}",
    }


# ---------------------------------------------------------------------------------------------
# Answers -> OGBench action
# ---------------------------------------------------------------------------------------------
def decode_movement(action: str, answers: dict) -> dict | None:
    """Axes, signs and steps (cm) the movement answers ask for; None when the answers hold no move."""
    if "step_Z" in answers:
        sign = "+" if action == "lift the cube" else "-"
        return {"axes": "Z", "signs": {"Z": sign}, "steps_cm": {"Z": int(answers["step_Z"]["choice"].split()[0])}}
    if "axes" not in answers:
        return None
    axes = answers["axes"]["choice"]
    return {"axes": axes,
            "signs": {ax: answers[f"sign_{ax}"]["choice"][0] for ax in axes},
            "steps_cm": {ax: int(answers[f"step_{ax}"]["choice"].split()[0]) for ax in axes}}


def to_action(next_action: str, move: dict | None, fingers: str, cm_per_unit: float) -> list[float]:
    """One OGBench action from the next action, the decoded move and the finger state."""
    a = [0.0, 0.0, 0.0, 0.0, 0.0]
    if next_action == "close the gripper on the cube":
        a[4] = GRIP_CLOSE
    elif next_action in ("open the gripper", "release the cube"):
        a[4] = GRIP_OPEN
    elif next_action == FINISHED:
        a[4] = 0.0
    else:
        a[4] = GRIP_CARRY if fingers == "holding" else GRIP_EMPTY
        if move is not None:
            for ax, step in move["steps_cm"].items():
                value = step / cm_per_unit
                a["XYZ".index(ax)] = max(-1.0, min(1.0, value if move["signs"][ax] == "+" else -value))
    return [round(v, 4) for v in a]


# ---------------------------------------------------------------------------------------------
# Comparison with the expert
# ---------------------------------------------------------------------------------------------
def path_length_cm(points: np.ndarray) -> float:
    return float(100 * np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))) if len(points) > 1 else 0.0


def deviation_cm(path: np.ndarray, reference: np.ndarray) -> dict:
    """Distance from every point of `path` to the nearest point of `reference`, in cm."""
    d = 100 * np.min(np.linalg.norm(path[:, None, :] - reference[None, :, :], axis=2), axis=1)
    return {"mean": round(float(d.mean()), 2), "p95": round(float(np.percentile(d, 95)), 2), "max": round(float(d.max()), 2)}


def summarize(states: list[dict], data: dict, expert_records: list[dict], stop: str) -> dict:
    eff = np.array([s["gripper"]["position_xyz"] for s in states])
    cube = np.array([s["cube"]["position_xyz"] for s in states])
    x_eff = data["proprio_effector_pos"]
    x_cube = data["privileged_block_0_pos"]
    last = states[-1]
    final_err = 100 * last["target_rel_cube"]["distance"]
    expert_final = 100 * float(np.linalg.norm(x_cube[-1] - data["privileged_target_block_pos"][-1]))
    phases_router = {a: sum(s["router"]["phase"] == a for s in states) for a in ACTIONS}
    phases_expert = {a: sum(r["phase"] == a for r in expert_records) for a in ACTIONS}
    decided = [s["router"] for s in states if s["router"].get("next_action")]
    right = [r["next_action"]["choice"] == r["phase"] for r in decided]
    moves = [r["movement_score"] for r in decided if r.get("movement_score")]
    return {
        "stop_reason": stop,
        "task_finished": last["router"]["phase"] == FINISHED,
        "simulator_success_flag": bool(last["success"]),
        "steps": len(states) - 1, "expert_steps": len(data["action"]) - 1,
        "final_cube_to_target_cm": round(final_err, 2), "expert_final_cube_to_target_cm": round(expert_final, 2),
        "cube_lifted_at_some_point": any(s["cube"]["state"] != "on_table" for s in states),
        "gripper_path_cm": round(path_length_cm(eff), 1), "expert_gripper_path_cm": round(path_length_cm(x_eff), 1),
        "cube_path_cm": round(path_length_cm(cube), 1), "expert_cube_path_cm": round(path_length_cm(x_cube), 1),
        "gripper_deviation_cm": {"run_to_expert": deviation_cm(eff, x_eff), "expert_to_run": deviation_cm(x_eff, eff)},
        "cube_deviation_cm": {"run_to_expert": deviation_cm(cube, x_cube), "expert_to_run": deviation_cm(x_cube, cube)},
        "steps_per_phase": {"run": phases_router, "expert": phases_expert},
        "next_action_agrees_with_rules": {"right": sum(right), "n": len(right)},
        "movement_agrees_with_rules": {"right": sum(m["all_right"] for m in moves), "n": len(moves)},
        "next_action_ms": {"mean": round(1000 * statistics.mean(r["next_action"]["seconds"] for r in decided), 0),
                           "median": round(1000 * statistics.median(r["next_action"]["seconds"] for r in decided), 0)} if decided else None,
        "step_ms_mean": round(1000 * statistics.mean(s["timing"]["step_seconds"] for s in states[:-1]), 0) if len(states) > 1 else None,
    }


# ---------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="openjev", choices=["openjev", "rules"])
    parser.add_argument("--episode", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--records", type=Path, default=None, help="test 8 records of the episode (default: found from the episode id)")
    parser.add_argument("--max-steps", type=int, default=None, help="step cap (default: 3 x the expert cycle)")
    parser.add_argument("--stall-steps", type=int, default=12, help="stop after this many steps without any change of the situation text")
    parser.add_argument("--finished-patience", type=int, default=3, help="stop after this many consecutive 'finished' answers against the rules")
    parser.add_argument("--cm-per-unit", type=float, default=CM_PER_UNIT)
    parser.add_argument("--wording", default="tuned", choices=list(GOALS))
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()

    records_path = args.records or (STAGE8 / f"episode-{args.episode}_steps.json" if args.episode == 42
                                    else STAGE8 / "holdout" / f"episode-{args.episode}_steps.json")
    expert_records = [r for r in json.loads(records_path.read_text())["records"] if r["in_scope"]]
    last_step = max(r["step"] for r in expert_records)
    data = load_episode(args.dataset, args.episode, 0, last_step, with_pixels=not args.no_images)
    max_steps = args.max_steps or 3 * (len(data["action"]) - 1)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_episode-{args.episode}_{args.policy}"
    out_dir = args.out_dir / run_name
    img_dir = out_dir / "images"
    (img_dir if not args.no_images else out_dir).mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / f"{run_name}.log").open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Closed loop, policy {args.policy}, episode {args.episode} (expert cycle: steps 0 to {last_step}), {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"action mapping: {args.cm_per_unit} cm per unit; gripper close {GRIP_CLOSE:+}, open {GRIP_OPEN:+}, carry {GRIP_CARRY:+}, empty move {GRIP_EMPTY:+}; "
        f"step ladder {STEP_SIZES} cm; stop at {max_steps} steps, after {args.stall_steps} unchanged steps, or after {args.finished_patience} 'finished' answers")
    log(f"goal: {GOALS[args.wording]}")

    engine = None
    if args.policy == "openjev":
        import ask_openjev

        kwargs = {"model": args.model} if args.model else {}
        engine, load_s = ask_openjev.load_engine(device=args.device, execution_mode=args.execution_mode, **kwargs)
        engine.model.branch_microbatch_size = args.microbatch
        log(f"engine loaded in {load_s:.1f} s, execution {engine.execution_mode}, microbatch {args.microbatch}")

    def predict(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        res = engine.predict(body)
        return res, time.perf_counter() - t0

    def decide(view: dict) -> dict:
        """Next action and movement answers of the policy for one router view."""
        out = {"next_action": None, "movement_answers": None, "movement_seconds": 0.0, "move": None}
        if engine is None:   # rules: the label itself, the expected move itself
            out["next_action"] = {"choice": view["phase"], "p": 1.0, "probabilities": None, "seconds": 0.0, "tokens": 0}
            m = view["expected_move"]
            if view["phase"] in MOVE_ACTIONS and m is not None and m["axes"] is not None:
                out["move"] = {"axes": m["axes"], "signs": m["signs"], "steps_cm": m["steps_cm"]}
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

    # ---- simulator at the first state of the episode --------------------------------------
    env = make_env()
    set_state(env, data, 0)
    frame = env.render()
    if engine is not None:   # warm-up: the first calls are slower
        view0 = router_view(build_state(sim_row(env), [0]), args.wording)
        for _ in range(3):
            decide(view0)
        log("warm-up done")

    states: list[dict] = []
    stop, stalled, finished_answers, previous_text = None, 0, 0, None
    log("\n" + "=" * 110 + "\nper step: fingers, rule label | answer p (ms) | move | OGBench action | realized move (cm), closure, contact\n" + "=" * 110)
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

        # stop rules evaluated on the state before any decision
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

        # decision and action
        t0 = time.perf_counter()
        d = decide(view)
        choice = d["next_action"]["choice"]
        view["next_action"], view["movement_answers"], view["move"] = d["next_action"], d["movement_answers"], d["move"]
        view["movement_score"] = None
        if choice == view["phase"] and d["movement_answers"] is not None and view["expected_move"] is not None:
            m = view["expected_move"]
            view["movement_score"] = score_movement({k: {"choice": v["choice"]} for k, v in d["movement_answers"].items()}, m) \
                if engine is not None else None
        action = to_action(choice, d["move"], view["fingers"], args.cm_per_unit)
        if choice == FINISHED:
            finished_answers += 1
        else:
            finished_answers = 0
        entry["action"] = {"values": action, "meaning": ACTION_MEANING, "source": args.policy}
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
                           "simulator_seconds": t_sim, "step_seconds": time.perf_counter() - t0}
        states.append(entry)

        ok = "OK   " if choice == view["phase"] else "WRONG"
        move_txt = "-" if d["move"] is None else d["move"]["axes"] + " " + " ".join(f"{ax}{d['move']['signs'][ax]}{d['move']['steps_cm'][ax]}" for ax in d["move"]["signs"])
        score = view["movement_score"]
        score_txt = "" if score is None else (" move OK" if score["all_right"] else " move WRONG")
        log(f"[step {t:>3}] {view['fingers']:<12} {view['phase']:<32} | {ok} {choice!r} p={d['next_action']['p']:.2f} "
            f"({1000 * d['next_action']['seconds']:.0f}+{1000 * d['movement_seconds']:.0f} ms) | {move_txt:<14}{score_txt} | a={action} | "
            f"d={realized['effector_delta_cm']} closure {realized['closure_after']:.2f} contact {realized['contact_after']:.2f}")
        if finished_answers >= args.finished_patience:
            stop = "router_finished"
            log(f"  stop ({stop}): {finished_answers} 'finished' answers in a row while the rules say {view['phase']!r}")
            break
        t += 1

    # ---- summary and JSON -------------------------------------------------------------------
    summary = summarize(states, data, expert_records, stop)
    log("\n--- summary ---")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    expert = [{"step": i, "effector_xyz": data["proprio_effector_pos"][i].tolist(), "cube_xyz": data["privileged_block_0_pos"][i].tolist(),
               "closure": float(np.asarray(data["proprio_gripper_opening"][i]).reshape(-1)[0]),
               "contact": float(np.asarray(data["proprio_gripper_contact"][i]).reshape(-1)[0]),
               "action": data["action"][i].tolist(), "phase": expert_records[i]["phase"] if i < len(expert_records) else None}
              for i in range(len(data["action"]))]
    out = {
        "source": {"dataset": str(args.dataset), "episode": args.episode, "expert_steps": [0, last_step], "records": str(records_path)},
        "policy": args.policy, "generated": stamp, "wording": args.wording, "goal": GOALS[args.wording],
        "actions": ACTIONS, "step_sizes_cm": STEP_SIZES, "high_cm": HIGH_CM,
        "mapping": {"cm_per_unit": args.cm_per_unit, "gripper": {"close": GRIP_CLOSE, "open": GRIP_OPEN, "carry": GRIP_CARRY, "empty_move": GRIP_EMPTY},
                    "action_meaning": ACTION_MEANING},
        "stop_rules": {"max_steps": max_steps, "stall_steps": args.stall_steps, "finished_patience": args.finished_patience},
        "summary": summary, "blocks": [0], "camera": CAMERA_FRONT_PIXELS, "conventions": CONVENTIONS,
        "expert": expert, "states": states,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"\nwrote {len(states)} states to {out_dir / (run_name + '.json')}")
    log_file.close()


if __name__ == "__main__":
    main()
