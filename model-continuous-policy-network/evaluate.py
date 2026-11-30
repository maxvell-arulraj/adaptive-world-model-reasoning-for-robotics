#!/usr/bin/env python3
"""Closed-loop evaluation: a trained policy (or the expert) drives the rollouts of evaluation suites in the simulator.

Each rollout runs ``common.run_episode`` with the stop monitor (cube within 4 cm of its target and fingers open), then
the round 3 settling check. A rollout whose setup never hands over is not counted (no policy step). Per rollout:
stop reason, stable success, actor steps, final cube-to-target distance, gripper command changes and the mean change
of the move command between two steps (smoothness).

Output per suite: ``<run>/eval/<suite>__<execution>__<checkpoint>.json`` (summary and every rollout). ``--keep-rows``
also writes the visited states with their expert labels (``.npz``, the format of ``sets/``): the DAgger data.

    MUJOCO_GL=egl <test 9 venv>/bin/python evaluate.py --runs train_runs/A_mlp-rel-bce_seed0 --suites val_clean val_setups
    MUJOCO_GL=egl <test 9 venv>/bin/python evaluate.py --expert --suites val_clean val_setups
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_CACHE: dict = {}


def run_one(job: dict) -> dict:
    import torch

    import common as c
    import policy_lib as pl

    torch.set_num_threads(1)
    spec = job["spec"]
    if job["run"] is None:
        actor = c.expert_action
    else:
        key = (job["run"], job["checkpoint"])
        if key not in _CACHE:
            _CACHE[key] = pl.load_run(Path(job["run"]), job["checkpoint"])
        model, cfg = _CACHE[key]
        actor = pl.PolicyActor(model, cfg, job["execution"])
    noise = c.Noise(np.random.default_rng(spec["seed"]), **spec["noise"]) if "noise" in spec else None
    t0 = time.perf_counter()
    try:
        out = c.run_episode(spec["kind"], spec["episodes"], actor, stages=spec.get("stages"), yaw=spec.get("yaw", "none"), noise=noise,
                            monitor=True)
    except Exception as exc:   # noqa: BLE001 - one failed rollout must not stop the suite
        return {"id": spec["id"], "error": repr(exc)}
    src = out["source"]
    a = out["executed"][src == c.SOURCES["actor"]]
    grip_changes = int((np.diff(np.sign(a[:, 4])) != 0).sum()) if len(a) > 1 else 0
    jerk = float(np.abs(np.diff(a[:, :4], axis=0)).mean()) if len(a) > 1 else 0.0
    res = {"id": spec["id"], "family": spec.get("family"), "stop": out["stop"], "stable_success": out["stable_success"],
           "within_tolerance": out["within_tolerance"], "handover_step": out["handover_step"], "actor_steps": out["actor_steps"],
           "steps": out["steps"], "final_cube_to_target_m": out.get("cube_to_target_m"), "grip_changes": grip_changes,
           "move_change": jerk, "seconds": round(time.perf_counter() - t0, 2)}
    if noise is None and len(a):                     # on-policy error: the policy's own command against the expert label
        e = out["expert"][src == c.SOURCES["actor"]]
        res["onpolicy_move_se_sum"] = float(((a[:, :4] - e[:, :4]) ** 2).mean(1).sum())
        res["onpolicy_grip_disagree_sum"] = int(((a[:, 4] > 0) != (e[:, 4] > 0)).sum())
        res["onpolicy_steps"] = int(len(a))
    if job["keep_rows"]:
        res["rows"] = {k: out[k] for k in ("raw", "other_cube", "expert", "executed", "source", "cube")}
    return res


def summarise(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r and r["handover_step"] is not None]
    n = len(ok)
    succ = [r for r in ok if r["stable_success"]]
    stops = {}
    for r in ok:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    fam = {}
    for r in ok:
        if r["family"]:
            f = fam.setdefault(r["family"], [0, 0])
            f[0] += r["stable_success"]
            f[1] += 1
    d = [r["final_cube_to_target_m"] for r in ok if r["final_cube_to_target_m"] is not None]
    n_on = sum(r.get("onpolicy_steps", 0) for r in ok)
    onpolicy = {"onpolicy_move_mse": sum(r["onpolicy_move_se_sum"] for r in ok if "onpolicy_steps" in r) / n_on,
                "onpolicy_grip_disagree": sum(r["onpolicy_grip_disagree_sum"] for r in ok if "onpolicy_steps" in r) / n_on} if n_on else {}
    return {"rollouts": n, "excluded_no_handover": sum(1 for r in results if "error" not in r and r["handover_step"] is None),
            "errors": sum(1 for r in results if "error" in r), "stable_success": len(succ), "success_rate": len(succ) / n if n else None,
            "stops": stops, "per_family": {k: {"success": v[0], "rollouts": v[1]} for k, v in sorted(fam.items())},
            "actor_steps_success_median": float(np.median([r["actor_steps"] for r in succ])) if succ else None,
            "final_cube_to_target_median_m": float(np.median(d)) if d else None,
            "grip_changes_mean": float(np.mean([r["grip_changes"] for r in ok])) if ok else None,
            "move_change_mean": float(np.mean([r["move_change"] for r in ok])) if ok else None, **onpolicy}


def make_pool(workers: int):
    return mp.get_context("spawn").Pool(workers)


def evaluate(runs: list[str | None], suites: list[str], execution: str | None, checkpoint: str, workers: int,
             keep_rows: bool = False, force: bool = False, quiet: bool = False, pool=None) -> dict:
    """Run the suites for every run (``None`` = the expert); a suite already evaluated is read back, not run again.
    ``pool``: a worker pool to reuse (the stage driver keeps one open)."""
    defs = json.loads((HERE / "manifest" / "eval_suites_v1.json").read_text())["suites"]
    for s in suites:                                  # a slice of a suite: "train_setups[0:1000]" (DAgger rollouts)
        if "[" in s:
            base, rng = s[:-1].split("[")
            lo, hi = (int(v) for v in rng.split(":"))
            defs[s] = defs[base][lo:hi]
    jobs, targets, done = [], {}, {}
    for run in runs:
        if run is None:
            run_dir, ex = HERE / "expert_reference", "expert"
        else:
            run_dir = Path(run) if Path(run).is_absolute() else HERE / run
            cfg = json.loads((run_dir / "config.json").read_text())
            ex = execution or ("first" if cfg["chunk"] == 1 else cfg.get("execution", "ens:0.0"))
        for s in suites:
            tag = s.replace("[", "_").replace(":", "-").replace("]", "")
            path = run_dir / "eval" / f"{tag}__{ex.replace(':', '')}__{checkpoint if run else 'oracle'}.json"
            if path.exists() and not force and not keep_rows:
                old = json.loads(path.read_text())["summary"]
                stale = "noise" not in defs[s][0] and "onpolicy_move_mse" not in old      # written before the on-policy error
                if not stale:
                    done[(str(run_dir), s)] = old
                    continue
            targets[(str(run_dir), s)] = path
            jobs += [{"run": None if run is None else str(run_dir), "checkpoint": checkpoint, "execution": ex, "spec": sp,
                      "keep_rows": keep_rows, "target": (str(run_dir), s)} for sp in defs[s]]
    results: dict = {k: [] for k in targets}
    if jobs:
        t0 = time.perf_counter()
        own = pool is None
        pool = make_pool(workers) if own else pool
        try:
            for r, job in zip(pool.imap(run_one, jobs, chunksize=2), jobs):
                results[job["target"]].append(r)
        finally:
            if own:
                pool.close()
                pool.join()
        if not quiet:
            print(f"  {len(jobs)} rollouts in {time.perf_counter() - t0:.0f} s", flush=True)
    summaries = {}
    for key, path in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        res = results[key]
        if keep_rows:
            popped = [(r, r.pop("rows", None)) for r in res]          # no array goes to the json file
            rows = [x for r, x in popped if x is not None and r.get("handover_step") is not None]
            kept = [r for r in res if "error" not in r and r.get("handover_step") is not None]
            np.savez_compressed(path.with_suffix(".npz"), **{k: np.concatenate([x[k] for x in rows]) for k in rows[0]},
                                run=np.concatenate([np.full(len(x["source"]), j, dtype=np.int32) for j, x in enumerate(rows)]),
                                step=np.concatenate([np.arange(len(x["source"]), dtype=np.int16) for x in rows]),
                                origin=np.concatenate([np.full(len(x["source"]), 4, dtype=np.int8) for x in rows]))
            assert len(kept) == len(rows)
        summ = summarise(res)
        path.write_text(json.dumps({"run": key[0], "suite": key[1], "summary": summ, "rollouts": res}, indent=1))
        summaries[key] = summ
    for key, path in targets.items():
        if not quiet:
            s = summaries[key]
            print(f"  {Path(key[0]).name} {key[1]}: {s['stable_success']}/{s['rollouts']} = {s['success_rate']:.3f} stops {s['stops']}", flush=True)
    return {**done, **summaries}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--expert", action="store_true", help="evaluate the expert itself under the same stop monitor")
    p.add_argument("--suites", nargs="+", default=["val_clean", "val_setups"])
    p.add_argument("--execution", default=None, help="chunk execution: first, ens:<m>, open:<n> (default: the run's own)")
    p.add_argument("--checkpoint", default="best", choices=["best", "last"])
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    p.add_argument("--keep-rows", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    runs = ([None] if a.expert else []) + a.runs
    evaluate(runs, a.suites, a.execution, a.checkpoint, a.workers, a.keep_rows, a.force)


if __name__ == "__main__":
    main()
