#!/usr/bin/env python3
"""Run models of the comparison on the scenes of ``scenes_v1.json`` (one process, models loaded once).

Every run goes through ``adaptive_wm.loop.run_episode`` of ``model-adaptive-world-model``: the same light scene, the
same disturbance (if the scene has one), the same stop rules (rules ``finished``, step cap 250 / 400, stall) and the
same settling check for every model. Models:

* ``router``: System 1 alone, the OpenJev router of test 14 (``mode="shadow"``: the confidence gate scores every
  proposal and logs what it would do, the router's proposal is always executed);
* ``adaptive``: router + confidence gate + LeWM / CEM computed path, design v3 (the defaults of ``run_adaptive.py``;
  ``--wm-samples 300 --wm-topk 30`` gives the upstream LeWM CEM search instead, as in ``cem300_run_all.sh``);
* ``continuous``: the continuous policy network (``A_mlp-rel-bce`` seed 0) alone;
* ``lewm``: LeWM + CEM alone (upstream CEM settings, replanning every 5 steps);
* ``fast_lewm``: fast LeWM + CEM alone (its own evaluation settings, replanning every 5 steps).

The world-model controllers plan toward the goal frames of ``goals/`` (``make_goals.py``). Output:
``runs/<model>/<scene id>/`` (the files of ``run_episode``: ``summary.json``, ``decisions.jsonl``, the log and the full
rollout JSON). A run whose ``summary.json`` exists is skipped, so a lane can be restarted; a run that raises writes
``error.txt`` and the lane goes on, then exits with code 1 so ``run_all.sh`` starts it again (the failed runs are done
again, the finished ones skipped). A fast LeWM server that does not answer in time (``TimeoutError``) stops the lane
at once.

    MUJOCO_GL=egl HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub \\
        <test 9 venv>/bin/python run_compare.py --models router adaptive
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import light  # noqa: E402

MODELS = ("router", "adaptive", "continuous", "lewm", "fast_lewm")


def stamp() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, choices=MODELS)
    p.add_argument("--scenes", type=Path, default=light.HERE / "scenes_v1.json")
    p.add_argument("--only", nargs="*", default=None, help="scene ids to run (default: all, in file order)")
    p.add_argument("--kind", choices=["single", "two"], default=None)
    p.add_argument("--out", type=Path, default=light.HERE / "runs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--continuous-run", default="A_mlp-rel-bce_seed0")
    p.add_argument("--wm-samples", type=int, default=900, help="adaptive: CEM samples (design v3: 900; upstream LeWM evaluation: 300)")
    p.add_argument("--wm-topk", type=int, default=90, help="adaptive: CEM elites kept (design v3: 90; upstream LeWM evaluation: 30)")
    p.add_argument("--cap-single", type=int, default=None, help="step cap of one-cube scenes (default: the scene's own, 250)")
    p.add_argument("--cap-two", type=int, default=None, help="step cap of two-cube scenes (default: the scene's own, 400)")
    a = p.parse_args()
    caps = {"single": a.cap_single, "two": a.cap_two}

    from adaptive_wm import loop, paths

    rl = loop.rl
    scenes = json.loads(a.scenes.read_text())["scenes"]
    if a.only:
        scenes = [s for s in scenes if s["id"] in set(a.only)]
    if a.kind:
        scenes = [s for s in scenes if s["kind"] == a.kind]
    todo = [(s, m) for s in scenes for m in a.models if not (a.out / m / s["id"] / "summary.json").exists()]
    print(f"[{stamp()}] {len(todo)} runs to do ({len(scenes)} scenes x {a.models}), output {a.out}", flush=True)
    if not todo:
        return

    t_load = time.perf_counter()
    router = gate = branch = None
    actors: dict = {}
    if {"router", "adaptive"} & set(a.models):
        from adaptive_wm.gate import ConfidenceGate

        router = rl.Router(a.device, "shared_prefix", 8)
        gate = ConfidenceGate(paths.DEFAULT_GATE_RUN, "smooth10", None, "retry", "cpu")
    if "adaptive" in a.models:
        from adaptive_wm.planner import WorldModelBranch
        from adaptive_wm.world_model import LeWorldModel

        wm = LeWorldModel(paths.LEWM_CHECKPOINT, a.device, paths.CONFIG_DIR / "lewm_action_stats.json")
        branch = WorldModelBranch(wm, 5, 5, a.wm_samples, 30, a.wm_topk, 1.0, 42, 25, True, True)   # defaults = design v3 (run_adaptive.py)
    import actors as ac

    if "continuous" in a.models:
        actors["continuous"] = ac.ContinuousActor(a.continuous_run)
    if "lewm" in a.models:
        actors["lewm"] = ac.LeWMActor(a.device)
    if "fast_lewm" in a.models:
        (a.out / "fast_lewm").mkdir(parents=True, exist_ok=True)
        actors["fast_lewm"] = ac.FastLeWMActor(a.out / "fast_lewm" / "server.log")
    for kind in ("single", "two"):             # one-time costs (simulator creation, router prompt cache) out of the timed runs
        first = next((s for s in scenes if s["kind"] == kind), None)
        if first is not None:
            sc = light.make_scene(kind, first["episodes"])
            if router is not None:
                router.warm_up(sc.observe().view, sc)
    print(f"[{stamp()}] models loaded in {time.perf_counter() - t_load:.0f} s", flush=True)

    n_errors = 0
    for spec_in, model in todo:
        sid = spec_in["id"]
        spec = {"id": sid, "split": "comparison_v1", "kind": spec_in["kind"], "episodes": spec_in["episodes"], "driver": model,
                "plan": spec_in["plan"], "plan_name": "+".join(spec_in["plan"]) or "control", "severity": spec_in["severity"],
                "seed": spec_in["seed"], "yaw": "geometric", "max_steps": min(spec_in["max_steps"], caps[spec_in["kind"]] or spec_in["max_steps"])}
        out_dir = a.out / model
        try:
            goals = light.RolloutGoals(sid)
            scene = light.make_scene(spec["kind"], spec["episodes"])
            scene.expert_steps = goals.n_steps
            extra = {"comparison": {"model": model, "scene": spec_in, "python": platform.python_version(), "max_steps": spec["max_steps"],
                                    "wm_samples": a.wm_samples if model == "adaptive" else None, "wm_topk": a.wm_topk if model == "adaptive" else None,
                                    "started": datetime.datetime.now().isoformat(timespec="seconds")}}
            kw = dict(quiet=True, extra=extra, scene=scene, yaw="geometric")
            if model == "router":
                out = loop.run_episode(spec, router, out_dir, gate=gate, mode="shadow", **kw)
            elif model == "adaptive":
                branch.solver.torch_gen.manual_seed(42)
                out = loop.run_episode(spec, router, out_dir, gate=gate, branch=branch, mode="adaptive", goals=goals,
                                       max_plans_in_row=3, cooldown_steps=12, **kw)
            else:
                out = loop.run_episode(spec, None, out_dir, mode="policy", actor=actors[model], goals=goals, **kw)
            s = out["summary"]
            print(f"[{stamp()}] {model:<10} {sid:<22} {s['stop_reason']:<15} steps {s['steps']:>3} stable {s['stable_success']!s:<5} "
                  f"{s['wall_seconds']:>6.1f} s  branches {s['branches']['system1']}/{s['branches']['world_model']}/{s['branches']['policy']}", flush=True)
        except TimeoutError:                         # hung fast LeWM server: stop it and the lane, run_all.sh starts the lane again
            if "fast_lewm" in actors:
                actors["fast_lewm"].proc.kill()
            raise
        except Exception:  # noqa: BLE001 - one failed run must not stop the lane
            n_errors += 1
            (out_dir / sid).mkdir(parents=True, exist_ok=True)
            (out_dir / sid / "error.txt").write_text(traceback.format_exc())
            print(f"[{stamp()}] {model:<10} {sid:<22} ERROR (see {out_dir / sid / 'error.txt'})\n{traceback.format_exc()}", flush=True)
    if "fast_lewm" in actors:
        actors["fast_lewm"].close()
    print(f"[{stamp()}] lane {a.models} done, {n_errors} runs raised", flush=True)
    if n_errors:
        sys.exit(1)                                  # run_all.sh starts the lane again; finished runs are skipped


if __name__ == "__main__":
    main()
