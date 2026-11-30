#!/usr/bin/env python3
"""Run the adaptive reasoning system on one closed-loop scene.

System 1 = the OpenJev-4B router of the stage 13 loop (test 14 configuration); the confidence gate = a round 9 network
of experiment 5; the computed path = LeWM + CEM. Every step the router proposes, the gate scores the proposal, and the
proposal is executed when the gate accepts it; when the gate rejects it (score at or above the threshold, inside the
gate's scope), the world-model branch plans toward the goal frame and executes the first block of its plan. See
README.md for the design and RESULTS.md for the checks, the results and the limitations.

Defaults come from the arguments below; ``--config file.json`` overrides them (keys = argument names with
underscores, e.g. ``{"threshold": 0.3, "gate_scope": "all"}``) and the command line overrides both. The resolved
configuration is written to ``<run>/config.json``.

    export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub MUJOCO_GL=egl
    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python run_adaptive.py --episode 101
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MUJOCO_GL", "egl")
from adaptive_wm import paths  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None, help="JSON file with argument defaults (keys = argument names with underscores)")
    g = p.add_argument_group("scene")
    g.add_argument("--setup", type=int, default=1, choices=[1, 2], help="1 = one cube (test 9 setup 1), 2 = two cubes (shadow / router_only only)")
    g.add_argument("--episode", type=int, default=101, help="dataset episode of the scene (cube 1)")
    g.add_argument("--cube2-episode", type=int, default=100, help="setup 2: episode of cube 2")
    g.add_argument("--plan", nargs="*", default=[], help=f"injections of rollout_loop ({', '.join(['early_close', 'offcentre_close', 'drop', 'nudge_cube', 'target_offset', 'descent_drift', 'repeated_close'])})")
    g.add_argument("--severity", default="moderate", choices=["mild", "moderate", "severe"])
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--max-steps", type=int, default=None, help="default: the stage 13 rule (250 for one cube, 400 for two, at least 3 x the expert)")
    g = p.add_argument_group("mode")
    g.add_argument("--mode", default="adaptive", choices=["adaptive", "shadow", "router_only"],
                   help="adaptive: the gate decides the branch; shadow: the gate scores, System 1 always executes; router_only: System 1 alone")
    g.add_argument("--router", default="openjev", choices=["openjev", "scripted"], help="scripted = rule policy answering as the router (fast tests only)")
    g.add_argument("--yaw", default="geometric", choices=["geometric", "network"], help="yaw command of router-executed approach steps (test 14 default)")
    g = p.add_argument_group("confidence gate")
    g.add_argument("--gate-run", type=Path, default=paths.DEFAULT_GATE_RUN, help="round 9 training run folder of experiment 5")
    g.add_argument("--gate-checkpoint", default="smooth10", choices=["smooth10", "best_ap", "best_loss", "last"], help="checkpoint rule (eval_v9 default smooth10)")
    g.add_argument("--threshold", type=float, default=None, help="gate threshold (default: the run's calibrated 90 %%-validation-recall threshold)")
    g.add_argument("--gate-scope", default="retry", choices=["retry", "grasp", "all"],
                   help="where a rejection is enforced: retry = after an observed failed grasp attempt (the causal part of the training domain), "
                        "grasp = any grasp attempt, all = everywhere")
    g.add_argument("--gate-device", default="cpu")
    g = p.add_argument_group("world-model branch")
    g.add_argument("--wm-checkpoint", type=Path, default=paths.LEWM_CHECKPOINT, help="folder with weights.pt and config.json of LeWM")
    g.add_argument("--wm-action-stats", type=Path, default=paths.CONFIG_DIR / "lewm_action_stats.json")
    g.add_argument("--wm-horizon", type=int, default=5, help="planned action blocks (5 steps each)")
    g.add_argument("--wm-exec-steps", type=int, default=5, help="simulator steps executed from each plan before System 1 is asked again")
    g.add_argument("--wm-samples", type=int, default=900, help="CEM samples per iteration (upstream LeWM evaluation: 300)")
    g.add_argument("--wm-iterations", type=int, default=30)
    g.add_argument("--wm-topk", type=int, default=90, help="CEM elites kept per iteration (upstream: 30)")
    g.add_argument("--wm-var-scale", type=float, default=1.0)
    g.add_argument("--wm-seed", type=int, default=42)
    g.add_argument("--wm-goal-offset", type=int, default=25, help="goal = expert frame this many steps after the matched expert step")
    g.add_argument("--no-warm-start", action="store_true")
    g.add_argument("--wm-action-box", default="box", choices=["box", "none"],
                   help="box: CEM candidates kept inside the executable action box [-1, 1] while scored; none: the upstream solver")
    g.add_argument("--max-plans-in-row", type=int, default=3,
                   help="after this many world-model plans without a System 1 step in between, the next rejection is overridden (0 = unbounded)")
    g.add_argument("--cooldown-steps", type=int, default=12, help="System 1 steps that follow such an override, rejections logged but not applied")
    g = p.add_argument_group("output and devices")
    g.add_argument("--out-dir", type=Path, default=paths.RUNS_DIR)
    g.add_argument("--tag", default=None)
    g.add_argument("--device", default="cuda:0", help="router and world model")
    g.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    g.add_argument("--microbatch", type=int, default=8)
    g.add_argument("--quiet", action="store_true")
    return p


def parse(argv=None) -> argparse.Namespace:
    p = build_parser()
    first, _ = p.parse_known_args(argv)
    if first.config is not None:
        cfg = json.loads(first.config.read_text())
        known = {a.dest for a in p._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            p.error(f"unknown keys in {first.config}: {unknown}")
        p.set_defaults(**cfg)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse(argv)
    from adaptive_wm import loop  # imports the router loop (rollout_loop) and sets the Hugging Face cache

    kind = "single" if args.setup == 1 else "two"
    if kind == "two" and args.mode == "adaptive":
        sys.exit("setup 2 (two cubes): the world-model branch is single-cube only; use --mode shadow or --mode router_only")
    episodes = [args.episode] if args.setup == 1 else [args.episode, args.cube2_episode]
    scene_name = f"episode-{args.episode}" if args.setup == 1 else f"episodes-{args.episode}-{args.cube2_episode}"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rid = f"{stamp}_{scene_name}_{args.mode}" + (f"_{args.tag}" if args.tag else "")
    spec = {"id": rid, "split": "closed_loop", "kind": kind, "episodes": episodes, "driver": "router", "plan": list(args.plan),
            "plan_name": "+".join(args.plan) or "control", "severity": args.severity, "seed": args.seed, "yaw": args.yaw}
    if args.max_steps:
        spec["max_steps"] = args.max_steps

    gate = branch = None
    if args.mode in ("adaptive", "shadow"):
        from adaptive_wm.gate import ConfidenceGate

        gate = ConfidenceGate(args.gate_run, args.gate_checkpoint, args.threshold, args.gate_scope, args.gate_device)
    if args.mode == "adaptive":
        from adaptive_wm.planner import WorldModelBranch
        from adaptive_wm.world_model import LeWorldModel

        wm = LeWorldModel(args.wm_checkpoint, args.device, args.wm_action_stats)
        branch = WorldModelBranch(wm, args.wm_horizon, args.wm_exec_steps, args.wm_samples, args.wm_iterations, args.wm_topk, args.wm_var_scale,
                                  args.wm_seed, args.wm_goal_offset, not args.no_warm_start, args.wm_action_box == "box")
    rl = loop.rl
    if args.router == "openjev":
        router = rl.Router(args.device, args.execution_mode, args.microbatch)
    else:
        router = loop.ScriptedRouter()
    scene = rl.make_scene(kind, episodes)
    router.warm_up(scene.observe().view, scene)
    resolved = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    extra = {"config": resolved, "argv": sys.argv[1:] if argv is None else list(argv), "python": platform.python_version(),
             "world_model_load": branch.wm.load_report if branch else None}
    run_dir = args.out_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**extra, "gate": gate.describe() if gate else None,
                                                     "world_model_branch": branch.settings if branch else None}, indent=1))
    out = loop.run_episode(spec, router, args.out_dir, gate=gate, branch=branch, mode=args.mode, yaw=args.yaw, quiet=args.quiet, extra=extra,
                           max_plans_in_row=args.max_plans_in_row, cooldown_steps=args.cooldown_steps)
    s = out["summary"]
    print(json.dumps({"run": str(run_dir), "stop_reason": s["stop_reason"], "steps": s["steps"], "stable_success": s["stable_success"],
                      "branches": s["branches"], "gate": s["gate"], "world_model": s["world_model"], "wall_seconds": s["wall_seconds"]}, indent=1))
    return out


if __name__ == "__main__":
    main()
