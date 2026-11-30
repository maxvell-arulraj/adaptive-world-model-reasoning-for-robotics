#!/usr/bin/env python3
"""DAgger for the policy baseline (stage F), with a data-volume control.

Iteration 0 is a behaviour-cloning run of an earlier stage (``--base``, e.g. ``C_mlp-k8``). Iteration ``k``:

1. the policy of iteration ``k - 1`` drives a slice of the training suites ``train_setups`` (a severe round 9 setup,
   then the policy) and ``train_noisy`` (noise on the policy's own commands), ``--per-iter`` rollouts of each, a new
   slice every iteration;
2. every visited state is labelled by the expert (``run_episode`` stores the label of every state);
3. the policy of iteration ``k`` is trained from scratch, same options and seed as the base run, on the training set
   plus the DAgger rows of iterations 1 to ``k`` (aggregation, as in the original DAgger; no mixing with the expert
   once the first policy exists).

Control (``ctrl``): the same slices driven by the expert instead of the policy, the same training. It has as many
extra rollouts from the same starts, so the gap between ``dagger-it<k>`` and ``ctrl-it<k>`` is the effect of the
policy's own states, not of more data.

Runs: ``train_runs/F_<tag>-dagger-it<k>_seed<s>`` and ``train_runs/F_<tag>-ctrl-it<k>_seed<s>``; the stage file
``ablation/stage_F.json`` is written so that ``results.py`` reads them (one configuration per iteration).

    MUJOCO_GL=egl <test 9 venv>/bin/python dagger.py --base C_mlp-k8 --tag mlpk8 --iters 3 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import evaluate as ev

HERE = Path(__file__).resolve().parent
TRAIN_KEYS_SKIPPED = {"name", "stage", "seed", "extra", "out", "feat_mean", "feat_std", "n_train_rows", "train_rows_by_origin",
                      "n_params", "started"}


def train_args(cfg: dict) -> list[str]:
    """train.py options that rebuild the base run's configuration."""
    args = []
    for k, v in cfg.items():
        if k in TRAIN_KEYS_SKIPPED or v is None:
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, list):
            args += [flag, *map(str, v)]
        else:
            args += [flag, str(v)]
    return args


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="<stage>_<config> of the behaviour-cloning run (iteration 0)")
    p.add_argument("--tag", required=True)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--per-iter", type=int, default=500, help="rollouts per training suite and iteration")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--no-control", action="store_true")
    a = p.parse_args()
    log = (HERE / "ablation" / "progress_F.log").open("a")

    def say(line: str) -> None:
        line = f"[{datetime.datetime.now():%H:%M:%S}] {line}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    stage_file = HERE / "ablation" / "stage_F.json"
    stage = json.loads(stage_file.read_text()) if stage_file.exists() else {"stage": "F", "seeds": [], "configs": []}
    stage["seeds"] = sorted(set(stage["seeds"]) | set(a.seeds))
    names = {c["name"] for c in stage["configs"]}
    for kind in ["dagger"] + ([] if a.no_control else ["ctrl"]):
        for k in range(1, a.iters + 1):
            n = f"{a.tag}-{kind}-it{k}"
            if n not in names:
                stage["configs"].append({"name": n, "from": f"F_{n}", "base": a.base, "iteration": k, "kind": kind})
    if f"{a.tag}-it0" not in names:
        stage["configs"].insert(0, {"name": f"{a.tag}-it0", "from": a.base, "base": a.base, "iteration": 0, "kind": "base"})
    stage_file.write_text(json.dumps(stage, indent=1))

    pool = ev.make_pool(a.workers)
    try:
        for seed in a.seeds:
            base = HERE / "train_runs" / f"{a.base}_seed{seed}"
            cfg = json.loads((base / "config.json").read_text())
            args = train_args(cfg)
            prev = {"dagger": base, "ctrl": base}
            extra = {"dagger": [], "ctrl": []}
            for k in range(1, a.iters + 1):
                lo, hi = (k - 1) * a.per_iter, k * a.per_iter
                slices = [f"train_setups[{lo}:{hi}]", f"train_noisy[{lo}:{hi}]"]
                for kind in ["dagger"] + ([] if a.no_control else ["ctrl"]):
                    src = prev[kind] if kind == "dagger" else HERE / "expert_reference"
                    ex = "expert" if kind == "ctrl" else ("first" if cfg["chunk"] == 1 else cfg.get("execution", "ens:0.0"))
                    ck = "oracle" if kind == "ctrl" else "best"
                    files = [src / "eval" / f"{s.replace('[', '_').replace(':', '-').replace(']', '')}__{ex.replace(':', '')}__{ck}.npz" for s in slices]
                    if not all(f.exists() for f in files):
                        summ = ev.evaluate([None if kind == "ctrl" else str(src)], slices, None, "best", a.workers, keep_rows=True,
                                           pool=pool, quiet=True)
                        rates = ", ".join(f"{s[1]} {v['success_rate']:.3f}" for s, v in summ.items())
                        say(f"{a.tag} seed {seed} it{k} {kind}: rollouts by {src.name}: {rates}")
                    extra[kind] += [str(f.relative_to(HERE)) for f in files]
                    name = f"{a.tag}-{kind}-it{k}"
                    out = HERE / "train_runs" / f"F_{name}_seed{seed}"
                    if not (out / "summary.json").exists():
                        cmd = [sys.executable, str(HERE / "train.py"), *args, "--name", name, "--stage", "F", "--seed", str(seed),
                               "--extra", *extra[kind]]
                        with (HERE / "logs" / "train" / f"F_{name}_seed{seed}.out").open("w") as fh:
                            code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
                        if code != 0:
                            say(f"{name} seed {seed}: TRAINING FAILED (exit {code})")
                            return
                    summ = ev.evaluate([str(out)], ["val_clean", "val_setups", "val_noisy"], None, "best", a.workers, pool=pool, quiet=True)
                    s = {kk[1]: v["success_rate"] for kk, v in summ.items()}
                    say(f"{name} seed {seed}: score {0.5 * (s['val_setups'] + s['val_noisy']):.3f} (setups {s['val_setups']:.3f}, "
                        f"noisy {s['val_noisy']:.3f}, clean {s['val_clean']:.3f})")
                    prev[kind] = out
    finally:
        pool.close()
        pool.join()
    say(f"DAgger {a.tag} finished")


if __name__ == "__main__":
    main()
