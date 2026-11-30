#!/usr/bin/env python3
"""Final evaluation of the finalists (best configuration of each model type, chosen on validation only): closed loop
on the test and held-out suites, offline action error on the test and held-out sets. Run once, after the selection.

Finalists: ``final/finalists.json``, ``{"<label>": {"config": "<stage>_<name>", "seeds": [0, 1, 2], "why": "..."}}``.
The expert is run on the same suites under the same stop monitor as the reference.

Output: ``final/results_final.csv`` (one line per finalist and seed), ``final/results_final.md`` (mean ± sd over the
seeds; per setup family on held-out set 2), the evaluation files in each run's ``eval/`` folder.

    MUJOCO_GL=egl <test 9 venv>/bin/python final_eval.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import evaluate as ev
import policy_lib as pl
import train as tr

HERE = Path(__file__).resolve().parent
SUITES = ["test_clean", "test_setups", "test_noisy", "heldout_two_cube", "heldout_failures"]
OFFLINE = ["test", "heldout_two_cube", "heldout_failures"]


def offline(run_dir: Path, set_name: str) -> dict:
    model, cfg = pl.load_run(run_dir, "best")
    data = tr.load_set(HERE / "sets" / f"{set_name}.npz")
    b = tr.Batches(data, cfg, np.asarray(cfg["feat_mean"], np.float32), np.asarray(cfg["feat_std"], np.float32), "cpu")
    with torch.no_grad():
        return tr.evaluate(model, b, cfg)


def ms(v):
    return f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    w = ap.parse_args().workers
    fin = json.loads((HERE / "final" / "finalists.json").read_text())
    pool = ev.make_pool(w)
    rows = []
    ref_dir = str(HERE / "expert_reference")
    try:
        ref = ev.evaluate([None], SUITES, None, "best", w, pool=pool)
        rows.append({"finalist": "expert (reference)", "config": "oracle", "seed": "-",
                     **{f"{s}_success": ref[(ref_dir, s)]["success_rate"] for s in SUITES},
                     **{f"{s}_n": ref[(ref_dir, s)]["rollouts"] for s in SUITES},
                     **{f"failures_{f}": v["success"] / v["rollouts"] for f, v in ref[(ref_dir, "heldout_failures")]["per_family"].items()}})
        for label, f in fin.items():
            for seed in f["seeds"]:
                d = HERE / "train_runs" / f"{f['config']}_seed{seed}"
                summ = ev.evaluate([str(d)], SUITES, f.get("execution"), "best", w, pool=pool)
                row = {"finalist": label, "config": f["config"], "seed": seed}
                for s in SUITES:
                    v = summ[(str(d), s)]
                    row[f"{s}_success"] = v["success_rate"]
                    row[f"{s}_n"] = v["rollouts"]
                for fam, v in summ[(str(d), "heldout_failures")]["per_family"].items():
                    row[f"failures_{fam}"] = v["success"] / v["rollouts"]
                row["move_change"] = float(np.mean([summ[(str(d), s)]["move_change_mean"] for s in SUITES]))
                for o in OFFLINE:
                    r = offline(d, o)
                    row[f"{o}_move_mse"] = r["move_mse"]
                    row[f"{o}_grip_acc"] = r["grip_acc"]
                rows.append(row)
                print(f"{label} seed {seed}: " + ", ".join(f"{s} {row[f'{s}_success']:.3f}" for s in SUITES), flush=True)
    finally:
        pool.close()
        pool.join()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / "final" / "results_final.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["# Final evaluation: test and held-out suites", "",
             "Stable success under the stop monitor; mean ± sd over the seeds. Rollouts per suite: "
             + ", ".join(f"`{s}` {rows[0][f'{s}_n']}" for s in SUITES) + ".", "",
             "| Finalist | Configuration | Seeds | " + " | ".join(SUITES) + " | Test move MSE (offline) |",
             "|---|---|---|" + "---|" * (len(SUITES) + 1)]
    for label in dict.fromkeys(r["finalist"] for r in rows):
        rs = [r for r in rows if r["finalist"] == label]
        off = ms([r["test_move_mse"] for r in rs]) if "test_move_mse" in rs[0] else "-"
        lines.append(f"| {label} | {rs[0]['config']} | {len(rs)} | " + " | ".join(ms([r[f'{s}_success'] for r in rs]) for s in SUITES)
                     + f" | {off} |")
    fams = sorted(k for k in keys if k.startswith("failures_"))
    lines += ["", "## Held-out set 2 per setup", "", "| Finalist | " + " | ".join(f[9:] for f in fams) + " |", "|---|" + "---|" * len(fams)]
    for label in dict.fromkeys(r["finalist"] for r in rows):
        rs = [r for r in rows if r["finalist"] == label]
        lines.append(f"| {label} | " + " | ".join(ms([r[f] for r in rs if f in r]) for f in fams) + " |")
    lines += ["", "## Why these finalists", ""] + [f"* **{k}** (`{v['config']}`): {v.get('why', '')}" for k, v in fin.items()]
    (HERE / "final" / "results_final.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
