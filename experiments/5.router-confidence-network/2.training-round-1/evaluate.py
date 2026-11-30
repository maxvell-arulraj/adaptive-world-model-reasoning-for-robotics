"""Evaluate a training run on one split of the dataset (the test split by default), with baselines.

Reported for the network: flag metrics at the deployed threshold of 0.5 (accuracy, precision, recall, F1,
confusion matrix, escalation rate), AUROC and average precision, a threshold sweep (recall and escalation
at each threshold), the breakdown per rule phase and per router answer, every positive step with its
predicted probability, and the yaw head against the geometric target (MAE and RMSE in action units and in
degrees per step, on open-finger steps) and against the expert's recorded yaw command (sign agreement on
saturated expert turns, MAE).

Baselines on the same split: a logistic regression on the same standardized features (class weights
balanced), and two rules on the router's own probabilities, "flag when the probability of the chosen action
is below t" and "flag when the smallest probability among the chosen action and the step answers is below
t", with t chosen on the validation split by F1. For the yaw command, the geometric target itself is
compared with the expert's command, next to the network.

Outputs in the run folder: evaluation_<split>.json, evaluation_<split>.md and pr_curve_<split>.png.

Example:
    .venv/bin/python 2.training-round-1/evaluate.py --run 2.training-round-1/runs/<timestamp>_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import confidence_net as cn  # noqa: E402
from train import INK, INK_2, GRID, SERIES, SURFACE, flag_metrics, load_dataset, yaw_metrics  # noqa: E402

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def fmt(v: float, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def rule_scores(data: dict, idx: np.ndarray, kind: str) -> np.ndarray:
    """A score in [0, 1] that is high when the router looks unsure: 1 - p_chosen, or 1 - min(p_chosen, step answers)."""
    names = data["feature_names"]
    p_chosen = data["X"][idx, names.index("router_p_chosen")]
    if kind == "p_chosen":
        return 1.0 - p_chosen
    step_cols = [i for i, n in enumerate(names) if n.startswith("move_p_step_")]
    asked = data["X"][idx, names.index("move_asked")] > 0
    out = 1.0 - p_chosen
    for k, row in enumerate(idx):
        if asked[k]:
            ps = data["X"][row, step_cols].reshape(3, len(cn.STEP_SIZES))
            maxes = [float(r.max()) for r in ps if r.sum() > 0]   # the step questions that were asked
            out[k] = 1.0 - min([p_chosen[k]] + maxes)
    return out


def best_threshold_by_f1(y: np.ndarray, score: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.02, 0.98, 49):
        f1 = flag_metrics(y, score, t)["f1"]
        if not np.isnan(f1) and f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def breakdown(keys: np.ndarray, y: np.ndarray, p: np.ndarray, order: list[str]) -> list[dict]:
    out = []
    for k in order:
        sel = keys == k
        if not sel.any():
            continue
        flagged = p[sel] >= cn.FLAG_THRESHOLD
        pos = y[sel] == 1
        out.append({"key": k, "n": int(sel.sum()), "n_pos": int(pos.sum()), "flagged": int(flagged.sum()),
                    "recall": float((flagged & pos).sum() / pos.sum()) if pos.sum() else float("nan"),
                    "false_alarms": int((flagged & ~pos).sum())})
    return out


def plot_pr(curves: list[tuple[str, np.ndarray, np.ndarray]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for color, (label, y, score) in zip(SERIES, curves):
        if y.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y, score)
        ax.plot(recall, precision, color=color, linewidth=2, label=label)
    ax.set_xlabel("recall", color=INK_2)
    ax.set_ylabel("precision", color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="training run folder")
    parser.add_argument("--dataset", type=Path, default=None, help="dataset npz (default: the one of the run)")
    parser.add_argument("--split", default="test", help="split name in the dataset: train, val, test, or test_perturbed (round 2)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = json.loads((args.run / "config.json").read_text())
    dataset = args.dataset or Path(config["dataset"])
    data = load_dataset(dataset)
    idx = {s: np.where(data["split"] == s)[0] for s in ("train", "val", "test")}
    sel = np.where(data["split"] == args.split)[0]
    if len(sel) == 0:
        raise SystemExit(f"no rows in split {args.split!r}; splits present: {sorted(set(data['split']))}")
    predictor = cn.Predictor(args.run, args.device)
    p, yaw = predictor.predict_many(data["X"][sel])
    y = data["flag"][sel]
    result: dict = {"run": str(args.run), "dataset": str(dataset), "split": args.split, "episodes": sorted(int(e) for e in set(data["episode"][sel])),
                    "n": int(len(sel)), "n_pos": int(y.sum()), "n_any_wrong": int(data["any_wrong"][sel].sum()), "best_epoch": predictor.config.get("best_epoch")}

    # ---- network: flag ------------------------------------------------------------------------
    result["network"] = {"flag": flag_metrics(y, p), "sweep": [{"threshold": t, **{k: v for k, v in flag_metrics(y, p, t).items() if k in ("precision", "recall", "escalation", "f1")}} for t in THRESHOLDS]}
    result["network"]["per_phase"] = breakdown(data["phase"][sel], y, p, cn.ACTIONS)
    result["network"]["per_router_action"] = breakdown(data["router_action"][sel], y, p, cn.ACTIONS)
    result["network"]["per_source"] = breakdown(data["source"][sel], y, p, ["replay", "perturbed"])
    result["network"]["per_fingers"] = breakdown(data["fingers"][sel], y, p, cn.FINGER_STATES)
    result["network"]["positives"] = [{"episode": int(data["episode"][i]), "step": int(data["step"][i]), "phase": str(data["phase"][i]),
                                       "router_action": str(data["router_action"][i]), "router_p": round(float(data["router_p"][i]), 3),
                                       "sub_labels": {k: int(data[k][i]) for k in ("na_wrong", "axes_wrong", "sign_wrong", "overshoot")},
                                       "p_wrong": round(float(p[k]), 3), "caught": bool(p[k] >= cn.FLAG_THRESHOLD)}
                                      for k, i in enumerate(sel) if y[k] == 1]
    result["network"]["short_steps"] = {"n": int(data["short"][sel].sum()), "flagged": int(((p >= cn.FLAG_THRESHOLD) & (data["short"][sel] == 1)).sum())}
    result["network"]["false_alarms"] = [{"episode": int(data["episode"][i]), "step": int(data["step"][i]), "phase": str(data["phase"][i]),
                                          "router_action": str(data["router_action"][i]), "router_p": round(float(data["router_p"][i]), 3),
                                          "short": int(data["short"][i]), "p_wrong": round(float(p[k]), 3)}
                                         for k, i in enumerate(sel) if y[k] == 0 and p[k] >= cn.FLAG_THRESHOLD][:50]

    # ---- network: yaw -------------------------------------------------------------------------
    mask = data["yaw_mask"][sel].astype(bool)
    expert = data["expert_dyaw"][sel]
    target = data["yaw_target"][sel]
    sat = mask & (np.abs(expert) >= 0.5)
    yaw_res = {"against_target": yaw_metrics(target, yaw, mask, data["yaw_gain_deg"]),
               "mean_abs_on_masked_out_steps": float(np.abs(yaw[~mask]).mean()) if (~mask).any() else float("nan"),
               "against_expert": {"n_saturated": int(sat.sum()),
                                  "network_sign_agreement": float(((yaw[sat] > 0) == (expert[sat] > 0)).mean()) if sat.any() else float("nan"),
                                  "target_sign_agreement": float(((target[sat] > 0) == (expert[sat] > 0)).mean()) if sat.any() else float("nan"),
                                  "network_mae": float(np.abs(yaw[mask] - expert[mask]).mean()) if mask.any() else float("nan"),
                                  "target_mae": float(np.abs(target[mask] - expert[mask]).mean()) if mask.any() else float("nan")},
               "per_phase": []}
    for ph in cn.ACTIONS:
        s = data["phase"][sel] == ph
        if s.any() and (mask & s).any():
            yaw_res["per_phase"].append({"phase": ph, **yaw_metrics(target[s], yaw[s], mask[s], data["yaw_gain_deg"])})
    result["network"]["yaw"] = yaw_res

    # ---- baselines ----------------------------------------------------------------------------
    from sklearn.linear_model import LogisticRegression

    scaler = cn.Scaler.fit(data["X"][idx["train"]])
    baselines: dict = {}
    if data["flag"][idx["train"]].sum() > 0:
        lr = LogisticRegression(class_weight="balanced", max_iter=5000, C=1.0)
        lr.fit(scaler.transform(data["X"][idx["train"]]), data["flag"][idx["train"]])
        p_lr = lr.predict_proba(scaler.transform(data["X"][sel]))[:, 1]
        baselines["logistic_regression"] = {"flag": flag_metrics(y, p_lr), "note": "balanced class weights, C 1.0, threshold 0.5"}
    else:
        p_lr = np.zeros(len(sel))
        baselines["logistic_regression"] = {"flag": None, "note": "no positive in the training split"}
    for kind in ("p_chosen", "p_min"):
        score_val, score = rule_scores(data, idx["val"], kind), rule_scores(data, sel, kind)
        t = best_threshold_by_f1(data["flag"][idx["val"]], score_val) if data["flag"][idx["val"]].sum() else 0.5
        baselines[f"rule_{kind}"] = {"threshold_on_val": t, "flag": flag_metrics(y, score, t), "auroc_ap_from_score": {k: flag_metrics(y, score)[k] for k in ("auroc", "ap")},
                                     "note": "flag when 1 - p is at or above the threshold chosen on the validation split by F1"}
    result["baselines"] = baselines

    plot_pr([("network", y, p), ("logistic regression", y, p_lr), ("rule: 1 - p chosen", y, rule_scores(data, sel, "p_chosen"))],
            args.run / f"pr_curve_{args.split}.png", f"Precision-recall on the {args.split} split ({int(y.sum())} positives of {len(sel)})")
    (args.run / f"evaluation_{args.split}.json").write_text(json.dumps(result, indent=1))

    # ---- markdown -----------------------------------------------------------------------------
    f = result["network"]["flag"]
    lines = [f"# Evaluation of {args.run.name} on the {args.split} split", "",
             f"Episodes {result['episodes']}: {result['n']} steps, {result['n_pos']} positives (flag), {result['n_any_wrong']} with any disagreement (flag or short step).", "",
             "| Method | Precision | Recall | F1 | AUROC | AP | Escalation | tp | fp | fn | tn |", "|---|---|---|---|---|---|---|---|---|---|---|",
             f"| network at 0.5 | {fmt(f['precision'])} | {fmt(f['recall'])} | {fmt(f['f1'])} | {fmt(f['auroc'])} | {fmt(f['ap'])} | {fmt(f['escalation'])} | {f['tp']} | {f['fp']} | {f['fn']} | {f['tn']} |"]
    for name, b in baselines.items():
        if b["flag"] is None:
            lines.append(f"| {name} | {b['note']} | | | | | | | | | |")
            continue
        bf = b["flag"]
        extra = b.get("auroc_ap_from_score", {"auroc": bf["auroc"], "ap": bf["ap"]})
        label = name + (f" (t {b['threshold_on_val']:.2f})" if "threshold_on_val" in b else "")
        lines.append(f"| {label} | {fmt(bf['precision'])} | {fmt(bf['recall'])} | {fmt(bf['f1'])} | {fmt(extra['auroc'])} | {fmt(extra['ap'])} | {fmt(bf['escalation'])} | {bf['tp']} | {bf['fp']} | {bf['fn']} | {bf['tn']} |")
    lines += ["", "## Threshold sweep of the network", "", "| Threshold | Precision | Recall | F1 | Escalation |", "|---|---|---|---|---|"]
    lines += [f"| {s['threshold']} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} | {fmt(s['escalation'])} |" for s in result["network"]["sweep"]]
    lines += ["", "## Per rule phase (network at 0.5)", "", "| Phase | n | Positives | Flagged | Recall | False alarms |", "|---|---|---|---|---|---|"]
    lines += [f"| {b['key']} | {b['n']} | {b['n_pos']} | {b['flagged']} | {fmt(b['recall'], 2)} | {b['false_alarms']} |" for b in result["network"]["per_phase"]]
    lines += ["", "## Per finger state and per source (network at 0.5)", "", "| Group | n | Positives | Flagged | Recall | False alarms |", "|---|---|---|---|---|---|"]
    lines += [f"| {b['key']} | {b['n']} | {b['n_pos']} | {b['flagged']} | {fmt(b['recall'], 2)} | {b['false_alarms']} |"
              for b in result["network"]["per_fingers"] + result["network"]["per_source"]]
    lines += ["", "## Every positive step", "", "| Episode | Step | Rules | Router | p router | Sub-labels | p wrong | Caught |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {q['episode']} | {q['step']} | {q['phase']} | {q['router_action']} | {q['router_p']} | "
              f"{', '.join(k for k, v in q['sub_labels'].items() if v)} | {q['p_wrong']} | {'yes' if q['caught'] else 'no'} |" for q in result["network"]["positives"]]
    ss = result["network"]["short_steps"]
    yt, ye = yaw_res["against_target"], yaw_res["against_expert"]
    lines += ["", f"Short steps (not positives): {ss['n']}, of which flagged {ss['flagged']}. False alarms listed in the JSON (first 50).", "",
              "## Yaw head", "",
              f"Against the geometric target on {yt['n']} open-finger steps: MAE {fmt(yt['mae'])} ({fmt(yt['mae_deg'], 2)} deg/step), RMSE {fmt(yt['rmse'])} ({fmt(yt['rmse_deg'], 2)} deg/step). "
              f"Mean |yaw| on the masked-out steps: {fmt(yaw_res['mean_abs_on_masked_out_steps'])}.", "",
              f"Against the expert's command on the {ye['n_saturated']} saturated expert turns: sign agreement network {fmt(ye['network_sign_agreement'])}, "
              f"target {fmt(ye['target_sign_agreement'])}; MAE to the expert on open-finger steps: network {fmt(ye['network_mae'])}, target {fmt(ye['target_mae'])}.", "",
              "| Phase | n open-finger steps | MAE deg/step | RMSE deg/step |", "|---|---|---|---|"]
    lines += [f"| {q['phase']} | {q['n']} | {fmt(q['mae_deg'], 2)} | {fmt(q['rmse_deg'], 2)} |" for q in yaw_res["per_phase"]]
    (args.run / f"evaluation_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
