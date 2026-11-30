#!/usr/bin/env python3
"""Run one stage of the round 9 ablation: every configuration of a stage file (``ablation/stage_<tag>.json``) with
every seed, several trainings at a time on the GPU (``--workers``). A configuration already run with a seed (a run
folder ``train_runs/*_<name>_seed<seed>`` holding ``summary.json``) is not run again.

Stage file: ``{"stage": "A", "seeds": [0, 1, 2], "common": [<train_v9 options>], "configs": [{"name": "...",
"args": [<train_v9 options>]}, ...]}``. Each training writes its output to ``logs/train/<name>_seed<seed>.out``; one
progress line per finished run goes to the screen and to ``ablation/progress_<tag>.log``.

    .venv/bin/python 10.training-round-9/run_ablation.py --stage A --workers 4
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent / ".venv" / "bin" / "python")
DATASET = HERE / "dataset_v9_grasp.npz"


def done(name: str, seed: int) -> Path | None:
    hits = sorted(p for p in (HERE / "train_runs").glob(f"*_{name}_seed{seed}") if (p / "summary.json").exists())
    return hits[-1] if hits else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    spec = json.loads((HERE / "ablation" / f"stage_{args.stage}.json").read_text())
    (HERE / "logs" / "train").mkdir(parents=True, exist_ok=True)
    progress = (HERE / "ablation" / f"progress_{args.stage}.log").open("a")

    def say(line: str) -> None:
        line = f"[{datetime.datetime.now():%H:%M:%S}] {line}"
        print(line, flush=True)
        progress.write(line + "\n")
        progress.flush()

    jobs = [(c["name"], s, spec.get("common", []) + c["args"]) for c in spec["configs"] for s in spec["seeds"]]
    todo = [j for j in jobs if done(j[0], j[1]) is None]
    say(f"stage {args.stage}: {len(spec['configs'])} configurations x {len(spec['seeds'])} seeds = {len(jobs)} runs, {len(todo)} to run, "
        f"{args.workers} at a time")

    def run(job: tuple) -> tuple:
        name, seed, extra = job
        cmd = [PY, str(HERE / "train_v9.py"), "--dataset", str(DATASET), "--name", name, "--stage", spec["stage"], "--seed", str(seed), *extra]
        t0 = time.time()
        with (HERE / "logs" / "train" / f"{name}_seed{seed}.out").open("w") as out:
            code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT)
        return name, seed, code, time.time() - t0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            name, seed, code, sec = f.result()
            d = done(name, seed)
            if code != 0 or d is None:
                say(f"{k}/{len(todo)} {name} seed {seed}: FAILED (exit {code}), see logs/train/{name}_seed{seed}.out")
                continue
            s = json.loads((d / "summary.json").read_text())["selection"]
            say(f"{k}/{len(todo)} {name} seed {seed}: val AP smooth10 {s['smooth10']['val_ap']:.3f} (epoch {s['smooth10']['epoch']}), "
                f"best {s['best_ap']['val_ap']:.3f} (epoch {s['best_ap']['epoch']}), macro {s['smooth10']['val_ap_macro']:.3f}; {sec:.0f} s")
    say(f"stage {args.stage} finished")
    progress.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
