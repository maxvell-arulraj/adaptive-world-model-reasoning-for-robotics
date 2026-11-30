#!/usr/bin/env python3
"""Run one stage of the policy ablation: train every configuration of ``ablation/stage_<tag>.json`` with every seed
(several trainings at a time on the GPU), then evaluate each trained run in closed loop on the validation suites
(one pool of simulator processes on the CPU, kept open for the whole stage).

Stage file: ``{"stage": "A", "seeds": [0, 1], "common": [<train.py options>], "configs": [{"name": "...", "args":
[<train.py options>]}, {"name": "...", "from": "<stage>_<name>", "execution": "open:4"}, ...]}``. A configuration with
``from`` trains nothing: it evaluates the runs of another configuration with another chunk execution. A run already
trained (``summary.json`` present) is not trained again, a suite already evaluated is not run again.

Training output: ``train_runs/<stage>_<name>_seed<seed>/`` and ``logs/train/<stage>_<name>_seed<seed>.out``. One
progress line per finished run goes to the screen and to ``ablation/progress_<tag>.log``.

    MUJOCO_GL=egl <test 9 venv>/bin/python run_stage.py --stage A
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import evaluate as ev

HERE = Path(__file__).resolve().parent
VAL_SUITES = ["val_clean", "val_setups", "val_noisy"]


def run_dir(name: str, seed: int) -> Path:
    return HERE / "train_runs" / f"{name}_seed{seed}"


def score(s: dict) -> float:
    return 0.5 * (s["val_setups"]["success_rate"] + s["val_noisy"]["success_rate"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True)
    p.add_argument("--train-parallel", type=int, default=3)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    spec = json.loads((HERE / "ablation" / f"stage_{a.stage}.json").read_text())
    (HERE / "logs" / "train").mkdir(parents=True, exist_ok=True)
    progress = (HERE / "ablation" / f"progress_{a.stage}.log").open("a")

    def say(line: str) -> None:
        line = f"[{datetime.datetime.now():%H:%M:%S}] {line}"
        print(line, flush=True)
        progress.write(line + "\n")
        progress.flush()

    train_jobs, eval_only = [], []
    for c in spec["configs"]:
        for s in spec["seeds"]:
            if "from" in c:
                eval_only.append((c["name"], s, run_dir(c["from"], s), c.get("execution"), c.get("checkpoint", "best")))
            else:
                train_jobs.append((c["name"], s, spec.get("common", []) + c["args"], c.get("execution")))
    say(f"stage {a.stage}: {len(train_jobs)} trainings, {len(eval_only)} extra evaluations, seeds {spec['seeds']}")

    def train(job):
        name, seed, extra, _ = job
        d = run_dir(f"{spec['stage']}_{name}", seed)
        if (d / "summary.json").exists():
            return job, 0, 0.0
        cmd = [sys.executable, str(HERE / "train.py"), "--name", name, "--stage", spec["stage"], "--seed", str(seed), *extra]
        t0 = time.time()
        with (HERE / "logs" / "train" / f"{spec['stage']}_{name}_seed{seed}.out").open("w") as out:
            code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
        return job, code, time.time() - t0

    def report(name, seed, d, execution, sec=None, checkpoint="best"):
        summ = ev.evaluate([str(d)], VAL_SUITES, execution, checkpoint, a.workers, pool=pool, quiet=True)
        s = {k[1]: v for k, v in summ.items()}
        t = json.loads((d / "summary.json").read_text())
        say(f"{name} seed {seed}: score {score(s):.3f} (setups {s['val_setups']['success_rate']:.3f}, noisy {s['val_noisy']['success_rate']:.3f}, "
            f"clean {s['val_clean']['success_rate']:.3f}); val move mse {t['val_best']['move_mse']:.4f}, grip acc {t['val_best']['grip_acc']:.4f}, "
            f"epoch {t['best_epoch']}" + (f"; trained in {sec:.0f} s" if sec else "") + (f"; execution {execution}" if execution else "") + (f"; checkpoint {checkpoint}" if checkpoint != "best" else ""))

    pool = ev.make_pool(a.workers)
    try:
        with ThreadPoolExecutor(max_workers=a.train_parallel) as tp:
            futures = [tp.submit(train, j) for j in train_jobs]
            for f in as_completed(futures):
                (name, seed, _, execution), code, sec = f.result()
                d = run_dir(f"{spec['stage']}_{name}", seed)
                if code != 0 or not (d / "summary.json").exists():
                    say(f"{name} seed {seed}: TRAINING FAILED (exit {code}), see logs/train/{spec['stage']}_{name}_seed{seed}.out")
                    continue
                report(name, seed, d, execution, sec)
        for name, seed, d, execution, checkpoint in eval_only:
            if not (d / "summary.json").exists():
                say(f"{name} seed {seed}: source run {d.name} missing")
                continue
            report(name, seed, d, execution, checkpoint=checkpoint)
    finally:
        pool.close()
        pool.join()
    say(f"stage {a.stage} finished")
    os.system(f"{sys.executable} {HERE / 'results.py'} > /dev/null")


if __name__ == "__main__":
    main()
