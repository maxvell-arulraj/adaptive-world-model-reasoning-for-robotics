#!/usr/bin/env python3
"""Generate the variants of a round 9 manifest in the simulator, one JSON per variant, resumable, with a time limit.

``9.training-round-8/generate_v8.py`` unchanged, reading and writing inside the round 9 folder (round 8 added two
things to ``8.training-round-7/generate_v7.py``):

* **synthetic layouts**: a variant with a ``layout`` (the synthetic held-out set) has its two cubes and its target moved
  to the layout's positions right after the scene is built, before the first step (``place_layout``: the cubes by the
  scene's own ``nudge_cube``, the target by its two target markers); the positions reached are written to the run's
  ``layout_reached``;
* **closed splits**: for the test split and both held-out splits the generation log holds the id and the time only,
  never the outcome.

The round 5 generator (``6.training-round-5/variant_loop.py``) runs every variant unchanged: the setup is driven by the
rule policy and the scripts, the router is asked only at the steps it executes, the stored step format, the early
stop on an established loop and the labels are those of round 5. Output: ``runs/<manifest>/<split>/<id>/<id>.json``
and ``.log``; ``generation.log`` holds one line per variant; ``failed_runs.jsonl`` one line per variant that raised. A
variant whose JSON exists without a ``.partial`` marker is skipped. ``--dry-run`` loads no model (the rule policy executes the router's steps) and writes
``manifest/rejected_<name>.json`` with the setups that did not reach the hand-over. ``--stop-at`` (epoch seconds)
starts no new variant after that time.

    MUJOCO_GL=egl <test 9 venv>/bin/python 10.training-round-9/generate_v9.py --manifest night1 --dry-run
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "6.training-round-5"))
import variant_loop as vl  # noqa: E402

rl, l5 = vl.rl, vl.l5
OPEN_SPLITS = ("train", "val")
_make_scene = rl.make_scene
_layout: list = [None]          # the layout of the variant being run (read by the scene factory below)


def place_layout(scene, layout: dict) -> dict:
    """Move cube 1, cube 2 and the target to the layout's xy (m), heights unchanged; return the positions reached."""
    import mujoco
    import numpy as np

    pos = scene.cube_positions()
    for k in range(1, scene.n_cubes + 1):
        key = f"cube_{k}"
        if key in layout:
            scene.nudge_cube(k, [layout[key][0] - pos[key][0], layout[key][1] - pos[key][1]])
    if "target" in layout:
        env, d = scene.env, scene.env._data
        t = np.array([layout["target"][0], layout["target"][1], scene.target_xyz[2]], dtype=float)
        ids = env._cube_target_mocap_ids
        d.mocap_pos[ids[0]] = t
        if scene.kind == "two":
            d.mocap_pos[ids[1]] = t + [0.0, 0.0, rl.st.CUBE_SIDE_M]
        mujoco.mj_forward(env._model, d)
        env.pre_step()
        env.post_step()
        mujoco.mj_forward(env._model, d)
        scene.target_xyz = [float(v) for v in t]
    reached = scene.cube_positions()
    return {**{k: [round(v, 4) for v in reached[k][:2]] for k in reached if k.startswith("cube_")}, "target": [round(v, 4) for v in scene.target_xyz[:2]]}


def make_scene_with_layout(kind, episodes, *a, **kw):
    scene = _make_scene(kind, episodes, *a, **kw)
    if _layout[0]:
        _layout[0]["layout_reached"] = place_layout(scene, _layout[0]["layout"])
    return scene


rl.make_scene = make_scene_with_layout          # variant_loop builds its scene through rl.make_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop-at", type=float, default=None, help="epoch seconds after which no new variant starts")
    args = parser.parse_args()

    manifest = json.loads((HERE / "manifest" / f"manifest_{args.manifest}.json").read_text())
    rollouts = manifest["rollouts"]
    out_dir = HERE / ("runs_dry" if args.dry_run else "runs") / args.manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_log = (out_dir / "generation.log").open("a")
    failed_path = out_dir / "failed_runs.jsonl"

    def glog(line: str) -> None:
        print(line, flush=True)
        gen_log.write(line + "\n")
        gen_log.flush()

    todo = [r for r in rollouts if not ((out_dir / r["split"] / r["id"] / f"{r['id']}.json").exists()
                                        and not (out_dir / r["split"] / r["id"] / ".partial").exists())]
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] generate manifest {args.manifest}: {len(todo)} variants to run of {len(rollouts)} "
         f"({len(rollouts) - len(todo)} already done), dry_run {args.dry_run}, stop_at "
         f"{datetime.datetime.fromtimestamp(args.stop_at).isoformat(timespec='seconds') if args.stop_at else None}")
    if not todo:
        return
    rl.install_stage13()
    router = None
    if not args.dry_run:
        router = rl.Router(args.device)
        glog(f"router {router.model_id} loaded in {router.load_seconds:.1f} s")
        scene = rl.make_scene(todo[0]["kind"], todo[0]["episodes"])
        router.warm_up(scene.observe().view, scene)
        glog("warm-up done")

    t_all, n_done, stopped = time.perf_counter(), 0, 0
    for i, spec in enumerate(todo):
        if args.stop_at and time.time() >= args.stop_at:
            stopped = len(todo) - i
            glog(f"time limit reached: {stopped} variants not started")
            break
        t0 = time.perf_counter()
        run_spec = dict(spec)
        _layout[0] = run_spec if spec.get("layout") else None     # the scene factory moves the cubes and writes layout_reached here
        try:
            out = vl.run_variant(run_spec, router, out_dir / spec["split"], quiet=True)
        except Exception as exc:   # noqa: BLE001 - one failed variant must not stop the batch
            with failed_path.open("a") as f:
                f.write(json.dumps({"id": spec["id"], "error": repr(exc), "traceback": traceback.format_exc(),
                                    "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} FAILED: {exc!r}")
            continue
        n_done += 1
        s = out["summary"]
        el = time.perf_counter() - t_all
        if spec["split"] not in OPEN_SPLITS:              # test and held-out sets: no outcome in the log
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} done | {time.perf_counter() - t0:.0f} s, ETA {(len(todo) - i - 1) * el / n_done / 60:.0f} min")
        else:
            _, meta = l5.label_windows(out)
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} setup_valid {s['setup_valid']} {s['stop_reason']} after {s['router_steps']} router steps, "
                 f"attempts {s.get('grasp_attempts')}, windows +{meta['n_positive']} -{meta['n_negative']} | {time.perf_counter() - t0:.0f} s, "
                 f"ETA {(len(todo) - i - 1) * el / n_done / 60:.0f} min")
    if args.dry_run:
        rejected = []
        for spec in todo:
            p = out_dir / spec["split"] / spec["id"] / f"{spec['id']}.json"
            if p.exists():
                summ = json.loads(p.read_text())["summary"]
                if not summ["setup_valid"]:
                    rejected.append({"split": spec["split"], "family": spec["family"], "episodes": spec["episodes"], "variant": spec["id"], "stop": summ["stop_reason"],
                                     "layout_type": (spec.get("layout") or {}).get("type")})
        (HERE / "manifest" / f"rejected_{args.manifest}.json").write_text(json.dumps(rejected, indent=1))
        glog(f"setups that did not reach the hand-over: {len(rejected)} (" + ", ".join(sorted({r['family'] + ': ' + r['stop'] for r in rejected})) + ")")
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] done: {n_done} variants in {(time.perf_counter() - t_all) / 60:.1f} min"
         + (f", {stopped} not started (time limit)" if stopped else ""))
    gen_log.close()


if __name__ == "__main__":
    main()
