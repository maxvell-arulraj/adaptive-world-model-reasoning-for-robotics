#!/usr/bin/env python3
"""Generate the variants of a round 7 manifest in the simulator, one JSON per variant, resumable, with a time limit.

The round 5 generator (``6.training-round-5/variant_loop.py``) runs every variant unchanged: the setup is driven by the
rule policy and the scripts, the router is asked only at the steps it executes, the stored step format, the early
stop on an established loop and the labels are those of round 5. Output: ``runs/<manifest>/<split>/<id>/<id>.json``
and ``.log``; ``generation.log`` holds one line per variant (test variants: the id and the time only, never the
outcome); ``failed_runs.jsonl`` one line per variant that raised. A variant whose JSON exists without a ``.partial``
marker is skipped. ``--dry-run`` loads no model (the rule policy executes the router's steps) and writes
``manifest/rejected_<name>.json`` with the setups that did not reach the hand-over. ``--stop-at`` (epoch seconds)
starts no new variant after that time.

    MUJOCO_GL=egl <test 9 venv>/bin/python 8.training-round-7/generate_v7.py --manifest trial --dry-run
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
        try:
            out = vl.run_variant(dict(spec), router, out_dir / spec["split"], quiet=True)
        except Exception as exc:   # noqa: BLE001 - one failed variant must not stop the batch
            with failed_path.open("a") as f:
                f.write(json.dumps({"id": spec["id"], "error": repr(exc), "traceback": traceback.format_exc(),
                                    "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
            glog(f"[{i + 1}/{len(todo)}] {spec['id']} FAILED: {exc!r}")
            continue
        n_done += 1
        s = out["summary"]
        el = time.perf_counter() - t_all
        if spec["split"] == "test":                       # held-out: no outcome in the log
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
                    rejected.append({"split": spec["split"], "family": spec["family"], "episodes": spec["episodes"], "variant": spec["id"], "stop": summ["stop_reason"]})
        (HERE / "manifest" / f"rejected_{args.manifest}.json").write_text(json.dumps(rejected, indent=1))
        glog(f"setups that did not reach the hand-over: {len(rejected)} (" + ", ".join(sorted({r['family'] + ': ' + r['stop'] for r in rejected})) + ")")
    glog(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] done: {n_done} variants in {(time.perf_counter() - t_all) / 60:.1f} min"
         + (f", {stopped} not started (time limit)" if stopped else ""))
    gen_log.close()


if __name__ == "__main__":
    main()
