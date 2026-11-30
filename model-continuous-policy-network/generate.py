#!/usr/bin/env python3
"""Generate the rollouts of a manifest in the simulator with the expert, in parallel, one file per set.

Every rollout runs the staged loop of ``common.py`` with the OGBench closed-loop oracle as the actor (no router, no
GPU). Output: ``generated/<manifest>/<set>.npz`` (one row per visited state: raw observation, expert label, executed
action, source of the executed action, run index, step) and ``generated/<manifest>/<set>_runs.json`` (one entry per
rollout: id, scene, origin, stop reason, steps, hand-over step, stable success). A set whose files exist is skipped.

    MUJOCO_GL=egl <test 9 venv>/bin/python model-continuous-policy-network/generate.py --manifest v1 --workers 10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter

import numpy as np

ARRAYS = ("raw", "other_cube", "expert", "executed", "source", "cube")


def run_one(spec: dict) -> dict:
    import common as c

    noise = None
    if spec["origin"] == "noisy":
        noise = c.Noise(np.random.default_rng(spec["seed"]), **spec["noise"])
    try:
        out = c.run_episode(spec["kind"], spec["episodes"], c.expert_action, stages=spec.get("stages"), yaw=spec.get("yaw", "none"), noise=noise)
    except Exception as exc:   # noqa: BLE001 - one failed rollout must not stop the set
        return {"id": spec["id"], "error": repr(exc)}
    out["id"] = spec["id"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="v1")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sets", nargs="*", default=None)
    args = parser.parse_args()

    import common as c

    manifest = json.loads((c.HERE / "manifest" / f"manifest_{args.manifest}.json").read_text())
    out_dir = c.HERE / "generated" / args.manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = args.sets or list(dict.fromkeys(r["set"] for r in manifest["rollouts"]))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for name in sets:
            if (out_dir / f"{name}.npz").exists():
                print(f"{name}: files exist, skipped", flush=True)
                continue
            specs = [{**r, "noise": manifest["noise"]} for r in manifest["rollouts"] if r["set"] == name]
            by_id = {s["id"]: s for s in specs}
            t0, results = time.perf_counter(), {}
            for i, out in enumerate(pool.imap_unordered(run_one, specs, chunksize=4)):
                results[out["id"]] = out
                if (i + 1) % 500 == 0:
                    print(f"  {name}: {i + 1}/{len(specs)} in {time.perf_counter() - t0:.0f} s", flush=True)
            runs, parts = [], {k: [] for k in ARRAYS + ("run", "step")}
            failed = []
            for s in specs:                                        # manifest order, whatever the order of arrival
                out = results[s["id"]]
                if "error" in out:
                    failed.append({"id": s["id"], "error": out["error"]})
                    continue
                idx = len(runs)
                meta = {k: v for k, v in by_id[s["id"]].items() if k not in ("stages", "noise")}
                runs.append({**meta, "stop": out["stop"], "steps": out["steps"], "handover_step": out["handover_step"],
                             "actor_steps": out["actor_steps"], "stable_success": out["stable_success"], "within_tolerance": out["within_tolerance"]})
                for k in ARRAYS:
                    parts[k].append(out[k])
                parts["run"].append(np.full(out["steps"], idx, dtype=np.int32))
                parts["step"].append(np.arange(out["steps"], dtype=np.int16))
            np.savez_compressed(out_dir / f"{name}.npz", **{k: np.concatenate(v) for k, v in parts.items()},
                                raw_fields=np.array(c.RAW_FIELDS), action_fields=np.array(c.ACTION_FIELDS))
            (out_dir / f"{name}_runs.json").write_text(json.dumps({"set": name, "sources": c.SOURCES, "runs": runs, "failed": failed}, indent=1))
            print(f"{name}: {len(runs)} rollouts, {sum(r['steps'] for r in runs)} rows in {time.perf_counter() - t0:.0f} s; stops "
                  f"{dict(Counter(r['stop'] for r in runs))}; stable success {sum(r['stable_success'] for r in runs)}; errors {len(failed)}", flush=True)


if __name__ == "__main__":
    main()
