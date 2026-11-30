#!/usr/bin/env python3
"""Generate the rollouts of a manifest in the simulator, one JSON per rollout, resumable.

Reads ``manifest/manifest_<name>.json`` (``make_manifest.py``) and runs every rollout of the chosen splits through
``rollout_loop.run_rollout``: the stage 13 loop (step options 0.5 and 2 cm, wording ``two_options``, rule margin), the
router asked at every step, the driver (router or rules) or the injections of the plan executing, the settling period and
the stable-completion checks at the end. Output: ``runs/<split>/<id>/<id>.json`` and ``.log``; ``generation.log`` holds one
line per rollout with its outcome and the running throughput, ``failed_runs.jsonl`` one line per rollout that raised,
with the traceback. A rollout whose JSON exists (and no ``.partial`` marker) is skipped, so the script can be started
again after an interruption; ``--redo`` runs it again.

    MUJOCO_GL=egl <test 9 venv>/bin/python 4.training-round-3/generate_rollouts.py --manifest v3 --splits train
    MUJOCO_GL=egl <test 9 venv>/bin/python 4.training-round-3/generate_rollouts.py --manifest pilot --rules-only   (no model)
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
import rollout_loop as rl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="v3", help="manifest name (manifest/manifest_<name>.json) or a path")
    parser.add_argument("--splits", nargs="+", default=None, help="splits to generate (default: all in the manifest)")
    parser.add_argument("--ids", nargs="+", default=None, help="only these rollout ids")
    parser.add_argument("--limit", type=int, default=None, help="at most this many rollouts (after skipping the ones already done)")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--rules-only", action="store_true", help="no router: every rollout is driven by the rules (dry run of the loop)")
    parser.add_argument("--redo", action="store_true", help="run rollouts again even when their JSON exists")
    parser.add_argument("--yaw", default="geometric", choices=["none", "geometric"], help="yaw command on the approach actions")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="shared_prefix", choices=["expanded", "shared_prefix"])
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--quiet", action="store_true", help="per-step lines go to the rollout log only")
    args = parser.parse_args()

    path = Path(args.manifest) if args.manifest.endswith(".json") else HERE / "manifest" / f"manifest_{args.manifest}.json"
    manifest = json.loads(path.read_text())
    rollouts = manifest["rollouts"]
    if args.splits:
        rollouts = [r for r in rollouts if r["split"] in args.splits]
    if args.ids:
        rollouts = [r for r in rollouts if r["id"] in args.ids]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gen_log = (args.out_dir / "generation.log").open("a")
    failed_path = args.out_dir / "failed_runs.jsonl"

    def glog(line: str) -> None:
        print(line)
        gen_log.write(line + "\n")
        gen_log.flush()

    todo, skipped = [], 0
    for r in rollouts:
        run_dir = args.out_dir / r["split"] / r["id"]
        done = (run_dir / f"{r['id']}.json").exists() and not (run_dir / ".partial").exists()
        if done and not args.redo:
            skipped += 1
            continue
        todo.append(r)
    if args.limit is not None:
        todo = todo[: args.limit]
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] generate {path.name}: {len(todo)} rollouts to run of {len(rollouts)} selected "
         f"({skipped} already done), rules_only {args.rules_only}, yaw {args.yaw}")
    if not todo:
        return

    rl.install_stage13()
    router = None
    if not args.rules_only:
        router = rl.Router(args.device, args.execution_mode, args.microbatch, args.model)
        glog(f"router {router.model_id} loaded in {router.load_seconds:.1f} s")
        first = todo[0]
        scene = rl.make_scene(first["kind"], first["episodes"])
        router.warm_up(scene.observe().view, scene)
        glog("warm-up done")

    t_all, steps_all, n_done = time.perf_counter(), 0, 0
    for i, spec in enumerate(todo):
        spec = dict(spec)
        if args.rules_only:
            spec["driver"] = "rules"
        split_dir = args.out_dir / spec["split"]
        t0 = time.perf_counter()
        try:
            out = rl.run_rollout(spec, router, split_dir, yaw=args.yaw, quiet=args.quiet)
        except Exception as exc:   # noqa: BLE001 - one failed rollout must not stop the batch
            tb = traceback.format_exc()
            with failed_path.open("a") as f:
                f.write(json.dumps({"id": spec["id"], "spec": spec, "error": repr(exc), "traceback": tb,
                                    "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} FAILED: {exc!r} (traceback in {failed_path.name})")
            continue
        s = out["summary"]
        n_done += 1
        steps_all += s["steps"]
        elapsed = time.perf_counter() - t_all
        rate = steps_all / elapsed if elapsed else 0.0
        remaining = sum(1 for _ in todo[i + 1:])
        eta = remaining * (elapsed / n_done) / 3600 if n_done else 0.0
        glog(f"[{i + 1}/{len(todo)}] {spec['id']} {spec['kind']} ep {spec['episodes']} {spec['driver']} {spec['plan_name']}/{spec['severity']}: "
             f"{s['stop_reason']} in {s['steps']} steps, stable {s['stable_success']}, injections {[x['name'] for x in s['injections_actual']]}, "
             f"attempts {s['grasp_attempts']}, flags {s['router_flag']}, {time.perf_counter() - t0:.0f} s | "
             f"{rate:.2f} steps/s, {elapsed / n_done:.0f} s per rollout, ETA {eta:.1f} h")
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] done: {n_done} rollouts, {steps_all} steps in {(time.perf_counter() - t_all) / 60:.1f} min")
    gen_log.close()


if __name__ == "__main__":
    main()
