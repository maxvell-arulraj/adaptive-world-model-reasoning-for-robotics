#!/usr/bin/env python3
"""Final evaluation of round 9 networks on the test split and the held-out sets.

Rule fixed before any test score is read: for every configuration given (one per network type, chosen on the
validation AP), every seed is scored at the checkpoint of its ``smooth10`` epoch (``--rule``); the decision threshold
of a seed is the score of the validation positive row at 90 % validation recall at that epoch (from its saved
``val_scores.npy``), never tuned on a held-out set.

Sets (datasets built by ``build_dataset_v9.py --set``):

* ``test`` (held-out set 2, ``dataset_v9_grasp_test.npz``): AP, AUROC, macro AP over the three failure types, AP per
  type, ECE, Brier, plain BCE, and at the validation threshold the recall (overall and per type), the precision and the
  share of rows flagged;
* ``stuck`` (held-out set 3, ``dataset_v9_grasp_stuck.npz``): at most ``--stuck-cap`` problem windows per run count
  (the first ones in time); the set holds almost no acceptable window, so only the recall at the validation threshold
  (overall and per type) and the mean score are reported;
* ``synth`` (held-out set 1, ``dataset_v9_grasp_synth.npz``): the same measures as ``test``;
* ``val``: the same measures from the saved validation scores, for reference.

Output (``eval/``): ``eval_runs.csv`` (one line per run and set), ``eval_summary.md`` (mean ± standard deviation over
the seeds per configuration and set; counts only, no run is listed) and ``figures/``.

    .venv/bin/python 10.training-round-9/eval_v9.py --configs E-mlp-d03-wd1e2 E-mlph-d03 E-gru-h32-g64 F-lstm-h32 F-gru-...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import types as pytypes
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_v9 as tv  # noqa: E402

t3, hn = tv.t3, tv.hn
TYPES = ("cube_pushed", "grip_slipped", "slow")
SETS = {"test": "dataset_v9_grasp_test.npz", "stuck": "dataset_v9_grasp_stuck.npz", "synth": "dataset_v9_grasp_synth.npz"}
OUT = HERE / "eval"


def threshold_at_recall(y: np.ndarray, p: np.ndarray, target: float = 0.9) -> float:
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[int(np.ceil(target * len(pos))) - 1])


def measures(y: np.ndarray, p: np.ndarray, t: np.ndarray, thr: float, ranking: bool = True) -> dict:
    out = {"rows": int(len(y)), "positives": int(y.sum()), **{f"positives_{k}": int((t == k).sum()) for k in TYPES}}
    at = p >= thr
    out.update({"recall": float(at[y == 1].mean()) if y.sum() else float("nan"),
                "precision": float(y[at].mean()) if at.any() else float("nan"), "flagged": float(at.mean()),
                "mean_score_pos": float(p[y == 1].mean()) if y.sum() else float("nan")})
    for k in TYPES:
        out[f"recall_{k}"] = float(at[t == k].mean()) if (t == k).any() else float("nan")
    if ranking and 0 < y.sum() < len(y):
        m = t3.flag_metrics(y, p)
        cal = t3.calibration(y, p)
        eps = 1e-6
        out.update({"ap": m["ap"], "auroc": m["auroc"], "ece": cal["ece"], "brier": cal["brier"],
                    "bce_plain": float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))})
        neg = y == 0
        aps = []
        for k in TYPES:
            sel = t == k
            out[f"ap_{k}"] = t3.flag_metrics(y[sel | neg], p[sel | neg])["ap"] if sel.any() else float("nan")
            if sel.any():
                aps.append(out[f"ap_{k}"])
        out["ap_macro"] = float(np.mean(aps)) if aps else float("nan")
    return out


def load_set(path: Path) -> dict:
    data = t3.load_dataset_v3(path)
    y, usable = t3.target_arrays(data, "outcome")
    return {"data": data, "y": y, "usable": usable, "types": tv.row_types(path, data, y, usable)}


def score(run: Path, cfg: dict, ckpt: Path, s: dict, rows: np.ndarray, device: torch.device) -> np.ndarray:
    data = s["data"]
    X = data["X"]
    if cfg["model"] == "mlp_hist" or cfg.get("summaries"):
        X = np.concatenate([X, t3.hist_summary_features(data)], axis=1)
    sc = json.loads((run / "scaler.json").read_text())
    x = torch.from_numpy(((X[rows] - np.asarray(sc["mean"])) / np.asarray(sc["std"])).astype(np.float32)).to(device)
    ns = pytypes.SimpleNamespace(**{k: cfg[k] for k in ("model", "gru_hidden", "gru_layers", "pooling", "hidden", "dropout")})
    model = tv.build_model(ns, cfg["n_features"], cfg["n_item"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    model.eval()
    with torch.no_grad():
        if cfg["model"] in ("gru", "lstm"):
            items = t3.history_items(data)
            win, lengths = t3.windows(data, items, rows, cfg["history_len"])
            hs = hn.HistoryScaler.load(run / "history_scaler.json")
            logit, _ = model(x, torch.from_numpy(hs.transform(win, lengths)).to(device), torch.from_numpy(lengths).to(device))
        else:
            logit, _ = model(x)
    return torch.sigmoid(logit).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--rule", default="smooth10", choices=["smooth10", "best_ap", "best_loss", "last"])
    parser.add_argument("--stuck-cap", type=int, default=3)
    parser.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS), help="held-out sets scored (validation is always scored)")
    parser.add_argument("--out-name", default="eval", help="file stem of the outputs (eval -> eval_runs.csv, eval_summary.md)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    sets = {k: load_set(HERE / v) for k, v in {"val": "dataset_v9_grasp.npz", **{k: SETS[k] for k in args.sets}}.items()}
    rows_of = {}
    for k, s in sets.items():
        r = np.where(s["usable"] & (s["data"]["split"] == "val"))[0] if k == "val" else np.where(s["usable"])[0]
        if k == "stuck":                                    # at most stuck_cap problem windows per run, the first in time
            keep, per = [], defaultdict(int)
            for i in sorted(r, key=lambda i: (str(s["data"]["rollout"][i]), int(s["data"]["step"][i]))):
                if s["y"][i] == 1:
                    ro = str(s["data"]["rollout"][i])
                    if per[ro] >= args.stuck_cap:
                        continue
                    per[ro] += 1
                keep.append(i)
            r = np.asarray(sorted(keep))
        rows_of[k] = r
    results = []
    pr_data = defaultdict(list)
    for name in args.configs:
        runs = sorted(p.parent for p in (HERE / "train_runs").glob(f"*_{name}_seed*/summary.json"))
        if not runs:
            sys.exit(f"no run of {name}")
        for run in runs:
            summ = json.loads((run / "summary.json").read_text())
            cfg = summ["config"]
            epoch = summ["selection"][args.rule]["epoch"]
            ckpt = {"best_ap": run / "checkpoint_best_ap.pt", "best_loss": run / "checkpoint_best_loss.pt",
                    "last": run / "checkpoint_last.pt"}.get(args.rule, run / "checkpoints" / f"epoch_{epoch:04d}.pt")
            vr = np.load(run / "val_rows.npz")
            rv = rows_of["val"]
            assert np.array_equal(vr["row"], rv), run          # the same validation rows as in training
            p_val = score(run, cfg, ckpt, sets["val"], rv, device).astype(np.float64)   # full precision (val_scores.npy is float16)
            thr = threshold_at_recall(vr["y"], p_val)
            base = {"config": name, "seed": cfg["seed"], "model": cfg["model"], "summaries": bool(cfg.get("summaries")), "epoch": epoch,
                    "threshold": thr, "n_params": cfg["n_params"]}
            results.append({**base, "set": "val", **measures(vr["y"], p_val, vr["type"], thr)})
            saved = {"val_y": vr["y"], "val_p": p_val, "val_type": vr["type"], "threshold": thr, "epoch": epoch}
            for k, s in sets.items():
                if k == "val" or k not in args.sets:
                    continue
                r = rows_of[k]
                p = score(run, cfg, ckpt, s, r, device).astype(np.float64)
                results.append({**base, "set": k, **measures(s["y"][r], p, s["types"][r], thr, ranking=(k != "stuck"))})
                saved.update({f"{k}_y": s["y"][r], f"{k}_p": p, f"{k}_type": s["types"][r]})
            (OUT / "scores" / args.out_name).mkdir(parents=True, exist_ok=True)
            np.savez(OUT / "scores" / args.out_name / f"{name}_seed{cfg['seed']}.npz", **saved)      # labels, scores and types only, no run id
            pr_data[name].append(saved)
        print(f"{name}: {len(runs)} runs scored", flush=True)
    keys = sorted({k for r in results for k in r}, key=lambda k: list(results[0]).index(k) if k in results[0] else 999)
    with (OUT / f"{args.out_name}_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)

    def agg(name: str, st: str, k: str) -> tuple[float, float]:
        v = np.asarray([r.get(k, float("nan")) for r in results if r["config"] == name and r["set"] == st], dtype=float)
        v = v[~np.isnan(v)]
        return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))

    def cell(name: str, st: str, k: str, d: int = 3) -> str:
        m, s = agg(name, st, k)
        return "-" if math.isnan(m) else f"{m:.{d}f} ± {s:.{d}f}"

    L = ["# Round 9 final evaluation (test and held-out sets)", "",
         f"Checkpoint rule `{args.rule}`; threshold of each seed = score at 90 % recall on its validation scores; mean ± standard deviation "
         f"over the seeds. Stuck set: at most {args.stuck_cap} problem windows per run. Counts only, no run listed.", ""]
    for st, title in (("val", "Validation (reference)"), ("test", "Test (held-out set 2)"), ("synth", "Synthetic two-cube (held-out set 1)")):
        if st != "val" and st not in args.sets:
            continue
        one = next(r for r in results if r["set"] == st)
        L += [f"## {title}", "", f"Rows {one['rows']}, problem windows {one['positives']} (cube pushed {one['positives_cube_pushed']}, grip slipped "
              f"{one['positives_grip_slipped']}, slow {one['positives_slow']}).", "",
              "| Configuration | AP | Macro AP | AP pushed | AP slipped | AP slow | AUROC | ECE | Recall at val. threshold | Precision | Flagged | Recall pushed / slipped / slow |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in args.configs:
            L.append(f"| {n} | {cell(n, st, 'ap')} | {cell(n, st, 'ap_macro')} | {cell(n, st, 'ap_cube_pushed', 2)} | {cell(n, st, 'ap_grip_slipped', 2)} | "
                     f"{cell(n, st, 'ap_slow', 2)} | {cell(n, st, 'auroc')} | {cell(n, st, 'ece')} | {cell(n, st, 'recall', 2)} | {cell(n, st, 'precision', 2)} | "
                     f"{cell(n, st, 'flagged', 2)} | {agg(n, st, 'recall_cube_pushed')[0]:.2f} / {agg(n, st, 'recall_grip_slipped')[0]:.2f} / "
                     f"{agg(n, st, 'recall_slow')[0]:.2f} |")
        L.append("")
    if "stuck" not in args.sets:
        (OUT / f"{args.out_name}_summary.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return
    one = next(r for r in results if r["set"] == "stuck")
    L += ["## Stuck (held-out set 3)", "", f"Rows {one['rows']}, problem windows counted {one['positives']} (cube pushed {one['positives_cube_pushed']}, "
          f"grip slipped {one['positives_grip_slipped']}, slow {one['positives_slow']}); AP is not reported (almost no acceptable window).", "",
          "| Configuration | Recall at val. threshold | Recall pushed / slipped / slow | Mean score of the problem windows |", "|---|---|---|---|"]
    for n in args.configs:
        L.append(f"| {n} | {cell(n, 'stuck', 'recall', 2)} | {agg(n, 'stuck', 'recall_cube_pushed')[0]:.2f} / {agg(n, 'stuck', 'recall_grip_slipped')[0]:.2f} / "
                 f"{agg(n, 'stuck', 'recall_slow')[0]:.2f} | {cell(n, 'stuck', 'mean_score_pos', 2)} |")
    (OUT / f"{args.out_name}_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    x = np.arange(len(args.configs))
    for ax, (key, lab) in zip(axes, (("ap", "AP"), ("ap_macro", "macro AP (3 types)"), ("recall", "recall at the validation threshold"))):
        for j, st in enumerate(("val", "test", "synth", "stuck")):
            if key != "recall" and st == "stuck":
                continue
            v = [agg(n, st, key) for n in args.configs]
            ax.bar(x + (j - 1.5) * 0.2, [a for a, _ in v], 0.2, yerr=[b for _, b in v], capsize=2, label=st)
        ax.set_xticks(x, args.configs, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(lab, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(f"Validation, test and held-out sets (rule {args.rule}, mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{args.out_name}_sets.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    for ax, st in zip(axes, ("val", "test", "synth", "stuck")):
        for j, k in enumerate(TYPES):
            v = [agg(n, st, f"recall_{k}") for n in args.configs]
            ax.bar(x + (j - 1) * 0.27, [a for a, _ in v], 0.27, yerr=[b for _, b in v], capsize=2, label=k.replace("_", " "))
        ax.set_xticks(x, args.configs, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{st}: recall per failure type at the validation threshold", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{args.out_name}_recall_types.png", dpi=130)
    plt.close(fig)

    from sklearn.metrics import precision_recall_curve
    pr_sets = [s for s in ("val", "test", "synth") if s == "val" or s in args.sets]
    fig, axes = plt.subplots(1, len(pr_sets), figsize=(5.5 * len(pr_sets), 4.8), squeeze=False)
    fig2, axes2 = plt.subplots(1, len(pr_sets), figsize=(5.5 * len(pr_sets), 4.8), squeeze=False)
    for ax, ax2, st in zip(axes[0], axes2[0], pr_sets):
        for k, n in enumerate(args.configs):
            color = plt.cm.tab10(k)
            for j, sv in enumerate(pr_data[n]):
                y, p = sv[f"{st}_y"], sv[f"{st}_p"]
                prec, rec, _ = precision_recall_curve(y, p)
                ax.plot(rec, prec, color=color, lw=0.9, alpha=0.6, label=n if j == 0 else None)
                b = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
                xs = [p[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
                ys = [y[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
                ax2.plot(xs, ys, "o-", color=color, lw=0.9, ms=3, alpha=0.6, label=n if j == 0 else None)
        ax.set_title(f"{st}: precision-recall (one line per seed)", fontsize=9)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax2.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax2.set_title(f"{st}: reliability (bins of 0.1, at least 5 rows)", fontsize=9)
        ax2.set_xlabel("mean score in the bin")
        ax2.set_ylabel("share of problem windows")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7)
    for f, stem in ((fig, "pr"), (fig2, "calibration")):
        f.tight_layout()
        f.savefig(OUT / "figures" / f"{args.out_name}_{stem}.png", dpi=130)
        plt.close(f)


if __name__ == "__main__":
    main()
