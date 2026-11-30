#!/usr/bin/env python3
"""Collect the ablation results (validation only) into ``ablation/results_runs.csv`` (one line per run and
execution), ``ablation/results_configs.csv`` and ``ablation/results.md`` (mean and standard deviation over the seeds,
one table per stage, sorted by the selection score).

Selection score: mean stable success of ``val_setups`` and ``val_noisy``. ``val_clean`` is reported as a check.

    <test 9 venv>/bin/python results.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUITES = ["val_clean", "val_setups", "val_noisy"]


def eval_file(d: Path, suite: str, execution: str, checkpoint: str = "best") -> dict | None:
    p = d / "eval" / f"{suite}__{execution.replace(':', '')}__{checkpoint}.json"
    return json.loads(p.read_text()) if p.exists() else None


def step_ratio(ev: dict, ref: dict) -> float | None:
    """Median ratio of policy steps to expert steps over the rollouts both finished (same rollout ids)."""
    exp = {r["id"]: r["actor_steps"] for r in ref["rollouts"] if r.get("stable_success")}
    v = [r["actor_steps"] / exp[r["id"]] for r in ev["rollouts"] if r.get("stable_success") and r["id"] in exp and exp[r["id"]] > 0]
    return float(np.median(v)) if v else None


REF = {s: json.loads((HERE / "expert_reference" / "eval" / f"{s}__expert__oracle.json").read_text()) for s in SUITES}


def collect() -> list[dict]:
    rows = []
    for sf in sorted((HERE / "ablation").glob("stage_*.json")):
        spec = json.loads(sf.read_text())
        for c in spec["configs"]:
            for seed in spec["seeds"]:
                src = c.get("from", f"{spec['stage']}_{c['name']}")
                d = HERE / "train_runs" / f"{src}_seed{seed}"
                if not (d / "summary.json").exists():
                    continue
                cfg = json.loads((d / "config.json").read_text())
                t = json.loads((d / "summary.json").read_text())
                ex = c.get("execution") or ("first" if cfg["chunk"] == 1 else cfg.get("execution", "ens:0.0"))
                full = {s: eval_file(d, s, ex, c.get("checkpoint", "best")) for s in SUITES}
                if any(v is None for v in full.values()):
                    continue
                ev = {s: v["summary"] for s, v in full.items()}
                row = {"stage": spec["stage"], "config": c["name"], "seed": seed, "run": d.name, "model": cfg["model"],
                       "features": cfg["features"], "gripper_loss": cfg["gripper_loss"], "history": cfg["history"], "chunk": cfg["chunk"],
                       "execution": ex, "origins": " ".join(map(str, cfg["origins"])), "scene_frac": cfg["scene_frac"],
                       "extra": len(cfg.get("extra", [])), "n_params": cfg["n_params"], "epochs": cfg["epochs"], "best_epoch": t["best_epoch"],
                       "train_seconds": t["train_seconds"], "val_loss": t["val_best"]["loss"], "val_move_mse": t["val_best"]["move_mse"],
                       "val_grip_acc": t["val_best"]["grip_acc"],
                       "val_move_mse_round9": t["val_best"].get("move_mse_round9"), "val_move_mse_noisy": t["val_best"].get("move_mse_noisy")}
                for s in SUITES:
                    row[f"{s}_success"] = ev[s]["success_rate"]
                    row[f"{s}_n"] = ev[s]["rollouts"]
                row["score"] = 0.5 * (row["val_setups_success"] + row["val_noisy_success"])
                row["grip_changes"] = np.mean([ev[s]["grip_changes_mean"] for s in SUITES])
                row["move_change"] = np.mean([ev[s]["move_change_mean"] for s in SUITES])
                row["steps_success_median"] = ev["val_clean"]["actor_steps_success_median"]
                row["onpolicy_move_mse"] = np.mean([ev[s].get("onpolicy_move_mse", np.nan) for s in ("val_clean", "val_setups")])
                row["onpolicy_grip_disagree"] = np.mean([ev[s].get("onpolicy_grip_disagree", np.nan) for s in ("val_clean", "val_setups")])
                row["steps_vs_expert"] = np.mean([step_ratio(full[s], REF[s]) or np.nan for s in ("val_clean", "val_setups")])
                for f, v in ev["val_setups"]["per_family"].items():
                    row[f"setups_{f}"] = v["success"] / v["rollouts"]
                rows.append(row)
    return rows


def ms(v: list[float], digits: int = 3) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return f"{np.mean(v):.{digits}f}" + (f" ± {np.std(v):.{digits}f}" if len(v) > 1 else "")


def main() -> None:
    rows = collect()
    if not rows:
        print("no results yet")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / "ablation" / "results_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["stage"], r["config"]), []).append(r)
    conf_rows = []
    for (stage, name), rs in groups.items():
        num = [k for k in keys if all(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) for r in rs) and k != "seed"]
        c = {"stage": stage, "config": name, "seeds": len(rs), **{k: rs[0][k] for k in ("model", "features", "gripper_loss", "history", "chunk", "execution", "origins")}}
        for k in num:
            c[f"{k}_mean"] = float(np.mean([r[k] for r in rs]))
            c[f"{k}_std"] = float(np.std([r[k] for r in rs]))
        conf_rows.append(c)
    ckeys = list(dict.fromkeys(k for r in conf_rows for k in r))
    with (HERE / "ablation" / "results_configs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ckeys)
        w.writeheader()
        w.writerows(conf_rows)

    lines = ["# Policy ablation, validation results", "",
             "Mean ± standard deviation over the seeds. Score: mean stable success on `val_setups` (validation scenes after a "
             "severe round 9 setup) and `val_noisy` (validation scenes with noise on the policy's commands). Offline: the "
             "kept checkpoint (lowest validation loss); move MSE on the first action, gripper accuracy. Smoothness: mean "
             "absolute change of the move command between two steps, mean gripper command changes per rollout. On-policy error: "
             "the policy's command against the expert label on the states the policy visits (`val_clean` and `val_setups`, no noise). "
             "Steps / expert: median ratio of actor steps to the expert's on the same rollout (both successful).", ""]
    for stage in sorted({r["stage"] for r in rows}):
        lines += [f"## Stage {stage}", "",
                  "| Configuration | Seeds | Params | Score | Setups | Noisy | Clean | On-policy move MSE | On-policy grip disagree | Steps / expert | Val move MSE | Val grip acc | Move change | Grip changes | Epoch |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        gs = [(name, rs) for (s, name), rs in groups.items() if s == stage]
        gs.sort(key=lambda g: -np.mean([r["score"] for r in g[1]]))
        for name, rs in gs:
            col = lambda k, dg=3: ms([r[k] for r in rs], dg)   # noqa: E731
            lines.append(f"| {name} | {len(rs)} | {rs[0]['n_params']} | {col('score')} | {col('val_setups_success')} | {col('val_noisy_success')} | "
                         f"{col('val_clean_success')} | {col('onpolicy_move_mse', 4)} | {col('onpolicy_grip_disagree', 4)} | {col('steps_vs_expert', 2)} | "
                         f"{col('val_move_mse', 4)} | {col('val_grip_acc', 4)} | {col('move_change')} | {col('grip_changes', 1)} | {col('best_epoch', 0)} |")
        lines.append("")
    (HERE / "ablation" / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
