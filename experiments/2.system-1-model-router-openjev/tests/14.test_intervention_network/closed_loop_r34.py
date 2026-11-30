#!/usr/bin/env python3
"""Test 14: the round 3 and round 4 networks of experiment 5 inside the stage 13 closed loop, in shadow or applied mode.

The loop is ``rollout_loop.run_rollout`` of experiment 5 (the stage 13 code: step options 0.5 and 2 cm, wording
``two_options``, rule margin; one cube or two cubes), driven by the router with no perturbation, with a monitor:

* ``shadow``: the network judges every router proposal (score, threshold, decision, yaw) and the judgement is stored,
  never applied; the yaw slot still carries the geometric target, as in the data the networks were trained on;
* ``apply``: at or above the run's validation-chosen threshold the step is handed to the rule policy, which stands in
  for the computed path (the world-model planner is not connected: see the README), with the geometric yaw; otherwise
  the router's proposal is executed with the network's yaw output on the approach actions (``--yaw network``) or the
  geometric target (``--yaw geometric``).

The round 4 monitor keeps its rolling history of the last 16 observations and executed actions, reset at the start of
the run and updated after every executed step, whatever the step's source: the same construction as in training.

Writes runs/<timestamp>_<scene>_<mode>_<tag>/ with the rollout JSON (one entry per visited state with the network's
judgement), the log, and summary.json with the outcome, the interventions and the post-hoc labels of the run.

    MUJOCO_GL=egl ../9.test_closed_loop/.venv/bin/python closed_loop_r34.py --setup 1 --episode 99 --run <run folder> --mode shadow --tag r3
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NET_DIR = ROOT / "experiments" / "5.router-confidence-network"
R3 = NET_DIR / "4.training-round-3"
sys.path.insert(0, str(R3))
sys.path.insert(0, str(NET_DIR))
import rollout_loop as rl  # noqa: E402
import labels_v3 as lv  # noqa: E402
import history_net as hn  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", type=int, default=1, choices=[1, 2])
    parser.add_argument("--episode", type=int, default=99)
    parser.add_argument("--cube2-episode", type=int, default=100)
    parser.add_argument("--run", type=Path, required=True, help="training run folder of experiment 5 (round 3 or round 4)")
    parser.add_argument("--mode", default="shadow", choices=["shadow", "apply"])
    parser.add_argument("--threshold", type=float, default=None, help="override the run's validation-chosen threshold")
    parser.add_argument("--yaw", default="geometric", choices=["geometric", "network"])
    parser.add_argument("--tag", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()

    monitor = hn.load_predictor(args.run)
    if args.threshold is not None:
        monitor.threshold = args.threshold
    kind = "single" if args.setup == 1 else "two"
    episodes = [args.episode] if args.setup == 1 else [args.episode, args.cube2_episode]
    scene_name = f"episode-{args.episode}" if args.setup == 1 else f"episodes-{args.episode}-{args.cube2_episode}"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rid = f"{stamp}_{scene_name}_{args.mode}" + (f"_{args.tag}" if args.tag else "")
    out_dir = args.out_dir or (HERE / ("1.classic_episode_setup" if args.setup == 1 else "2.extended_episode_setup") / "runs")
    spec = {"id": rid, "split": "closed_loop", "kind": kind, "episodes": episodes, "driver": "router", "plan": [], "plan_name": "control",
            "severity": "moderate", "seed": args.seed, "yaw": args.yaw}
    rl.install_stage13()
    router = rl.Router(args.device, args.execution_mode, args.microbatch)
    scene = rl.make_scene(kind, episodes)
    router.warm_up(scene.observe().view, scene)
    out = rl.run_rollout(spec, router, out_dir, monitor=monitor, monitor_mode=args.mode, yaw=args.yaw)

    # post-hoc labels of the run's own decisions (router continuation; in apply mode the stand-in steps cut the windows)
    decisions, meta = lv.label_rollout(out)
    judged = [(d, out["states"][d.index]["network"]) for d in decisions if out["states"][d.index].get("network")]
    rule_conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    out_conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "masked_flagged": 0, "masked": 0}
    for d, j in judged:
        r, f = bool(d.rule["rule_flag"]), bool(j["intervene"])
        rule_conf["tp" if (r and f) else "fp" if (f and not r) else "fn" if (r and not f) else "tn"] += 1
        if d.mask:
            out_conf["masked"] += 1
            out_conf["masked_flagged"] += int(f)
        else:
            o = d.outcome == 1
            out_conf["tp" if (o and f) else "fp" if (f and not o) else "fn" if (o and not f) else "tn"] += 1
    s = out["summary"]
    summary = {"run": rid, "scene": scene_name, "setup": args.setup, "network_run": str(args.run), "model": monitor.config.get("model"),
               "target": monitor.config.get("target"), "mode": args.mode, "threshold": monitor.threshold, "yaw": args.yaw,
               "stop_reason": s["stop_reason"], "steps": s["steps"], "stable_success": s["stable_success"], "stable": s["stable"], "task": s["task"],
               "grasp_attempts": s["grasp_attempts"], "yaw_offset_at_first_close_deg": s["yaw_offset_at_first_close_deg"],
               "judged": len(judged), "interventions": sum(j["intervene"] for _, j in judged), "intervened_steps": [d.step for d, j in judged if j["intervene"]],
               "router_wrong_per_rules": sum(d.rule["rule_flag"] for d, _ in judged), "rule_confusion": rule_conf,
               "outcome_confusion_post_hoc": out_conf, "outcome_class": meta["outcome_class"],
               "network_ms_mean": s.get("monitor", {}).get("network_ms_mean"), "step_ms_mean": s.get("step_ms_mean"), "wall_seconds": s["wall_seconds"],
               "stand_in": "rule policy of the stage 13 geometry (no world-model planner connected)" if args.mode == "apply" else None}
    (out_dir / rid / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
