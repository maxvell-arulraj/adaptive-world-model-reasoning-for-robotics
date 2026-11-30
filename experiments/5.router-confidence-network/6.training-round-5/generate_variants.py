#!/usr/bin/env python3
"""Generate the variants of a round 5 manifest in the simulator, one JSON per variant, resumable.

Reads ``manifest/manifest_<name>.json`` (``make_variant_manifest.py``) and runs every variant through
``variant_loop.run_variant``. Output: ``runs/<manifest>/<split>/<id>/<id>.json`` and ``.log``; ``generation.log`` holds
one line per variant with the condition reached, the stop reason and the window labels of ``labels_v5``;
``failed_runs.jsonl`` one line per variant that raised. A variant whose JSON exists without a ``.partial`` marker is
skipped; ``--redo`` runs it again. ``--dry-run`` loads no model: the rule policy executes the steps of the router, which
checks that every setup reaches its condition (seconds per variant); dry runs go to ``runs_dry/``.

    MUJOCO_GL=egl <test 9 venv>/bin/python 6.training-round-5/generate_variants.py --manifest pilot --dry-run
    MUJOCO_GL=egl <test 9 venv>/bin/python 6.training-round-5/generate_variants.py --manifest pilot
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
sys.path.insert(0, str(HERE))
import variant_loop as vl  # noqa: E402

rl, l5 = vl.rl, vl.l5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="manifest name (manifest/manifest_<name>.json)")
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="no router: the rule policy executes the router's steps")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--quiet", action="store_true", help="per-step lines go to the variant log only")
    args = parser.parse_args()

    manifest = json.loads((HERE / "manifest" / f"manifest_{args.manifest}.json").read_text())
    rollouts = manifest["rollouts"]
    if args.splits:
        rollouts = [r for r in rollouts if r["split"] in args.splits]
    if args.ids:
        rollouts = [r for r in rollouts if r["id"] in args.ids]
    out_dir = HERE / ("runs_dry" if args.dry_run else "runs") / args.manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_log = (out_dir / "generation.log").open("a")
    failed_path = out_dir / "failed_runs.jsonl"

    def glog(line: str) -> None:
        print(line)
        gen_log.write(line + "\n")
        gen_log.flush()

    todo, skipped = [], 0
    for r in rollouts:
        run_dir = out_dir / r["split"] / r["id"]
        if (run_dir / f"{r['id']}.json").exists() and not (run_dir / ".partial").exists() and not args.redo:
            skipped += 1
            continue
        todo.append(r)
    if args.limit is not None:
        todo = todo[: args.limit]
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] generate manifest {args.manifest}: {len(todo)} variants to run of {len(rollouts)} "
         f"selected ({skipped} already done), dry_run {args.dry_run}")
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

    t_all, router_steps_all, n_done = time.perf_counter(), 0, 0
    for i, spec in enumerate(todo):
        t0 = time.perf_counter()
        try:
            out = vl.run_variant(dict(spec), router, out_dir / spec["split"], quiet=args.quiet)
        except Exception as exc:   # noqa: BLE001 - one failed variant must not stop the batch
            with failed_path.open("a") as f:
                f.write(json.dumps({"id": spec["id"], "error": repr(exc), "traceback": traceback.format_exc(),
                                    "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} FAILED: {exc!r} (traceback in {failed_path.name})")
            continue
        s = out["summary"]
        n_done += 1
        router_steps_all += s["router_steps"]
        windows, meta = l5.label_windows(out)
        reached = s["events"][0].get("reached", {}) if s["events"] else {}
        elapsed = time.perf_counter() - t_all
        glog(f"[{i + 1}/{len(todo)}] {spec['id']} ep {spec['episodes']} yaw {spec['yaw']} {json.dumps(spec['params'])}: hand-over at {s['handover_step']}, "
             f"reached {json.dumps({k: reached.get(k) for k in ('fingers', 'gripper_height_cm', 'cube_offset_xy_cm', 'target_offset_xy_cm')})}, "
             f"{s['stop_reason']} after {s['router_steps']} router steps, stable {s['stable_success']} | windows +{meta['n_positive']} "
             f"-{meta['n_negative']} masked {meta['n_masked']}, problems {meta['problem_categories']}, errors {meta['error_types']} | "
             f"{time.perf_counter() - t0:.0f} s, {router_steps_all / elapsed:.2f} router steps/s, ETA {(len(todo) - i - 1) * elapsed / n_done / 60:.0f} min")
    if args.dry_run:                                   # families whose setup failed: the manifest maker can redraw their episodes
        rejected = []
        for spec in todo:
            p = out_dir / spec["split"] / spec["id"] / f"{spec['id']}.json"
            if p.exists() and not json.loads(p.read_text())["summary"]["setup_valid"]:
                rejected.append({"split": spec["split"], "mechanism": spec["family"], "episodes": spec["episodes"], "variant": spec["id"],
                                 "stop": json.loads(p.read_text())["summary"]["stop_reason"]})
        (HERE / "manifest" / f"rejected_{args.manifest}.json").write_text(json.dumps(rejected, indent=1))
        glog(f"setups that did not reach the hand-over: {len(rejected)} ({[r['variant'] + ': ' + r['stop'] for r in rejected]})")
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] done: {n_done} variants, {router_steps_all} router steps in "
         f"{(time.perf_counter() - t_all) / 60:.1f} min")
    gen_log.close()


if __name__ == "__main__":
    main()
