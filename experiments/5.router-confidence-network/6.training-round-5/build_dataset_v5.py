#!/usr/bin/env python3
"""Build the round 5 dataset: one row per non-overlapping decision window, plus the full step sequences.

Sources, each kept in the split fixed before generation:

* the router-driven rollouts of round 3 (``4.training-round-3/runs``, read only), relabelled with the windows of
  ``labels_v5``: origin ``source_round3``;
* the generated variants of the round 5 manifests (``runs/<manifest>``): origin ``sourced`` or ``designed`` as fixed in
  the manifest. Variants whose setup did not reach the hand-over hold no window and are skipped.

The file has the layout of ``dataset_v3.npz``, so ``train_r3.py`` (round 3 MLP, round 4 GRU) reads it unchanged:

* ``X``: the 71 features of schema v3 at the first step of each window (state, task context, router proposal);
* ``outcome`` / ``outcome_mask``: the window label of specification v5.0 and its usable flag; further label columns hold
  the reason class (``immediate_error``, ``prolonged``), the slow-recovery fields, the window length, the number of stored
  steps before the window (``history_available``), the rule-disagreement family, the yaw target, the causal summaries of
  the hand-designed history baseline, and the per-step label of specification v3.1 at the same decision (``outcome_v31``,
  ``outcome_v31_mask``) for comparison;
* metadata per row, including ``category``, ``mechanism``, ``origin``, ``family_id`` and ``manifest``;
* ``seq_obs`` / ``seq_act``: the observation block and the executed action of **every** live step of every trajectory,
  setup steps included, so the history windows of 8 and 16 steps before a decision are the real preceding steps.

``--train-origins`` restricts the training rows to some origins while the other splits stay complete: the dataset
``v5_source`` (training rows from the round 3 rollouts only) is the reference that the expansion is measured against.

    .venv/bin/python 6.training-round-5/build_dataset_v5.py --name v5 --manifests pilot pilot2 batch1a batch1b --splits train val
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NET = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(NET))
import confidence_net as cn  # noqa: E402
import labels_v5 as l5  # noqa: E402

lv = l5.lv
SCHEMA = "v3"
LABEL_COLUMNS = ["outcome", "outcome_mask", "rule_flag", "rule_na_wrong", "rule_axes_wrong", "rule_sign_wrong", "rule_overshoot", "rule_short",
                 "rule_any_wrong", "outcome_rules", "yaw_target", "yaw_mask", "steps_since_progress", "grasp_attempts_so_far", "steps_in_stage",
                 "hold_losses_so_far", "evidence_steps", "window_len", "immediate_error", "prolonged", "slow_recovery", "steps_to_progress",
                 "history_available", "outcome_v31", "outcome_v31_mask"]
META_COLUMNS = ["rollout", "split", "kind", "episodes", "driver", "plan", "severity", "step", "index", "phase", "fingers", "router_action",
                "router_p", "executed_by", "injection_active", "stage", "global_stage", "outcome_reason", "window_cut_by", "outcome_class",
                "stable_success", "stop_reason", "cube", "category", "mechanism", "origin", "family_id", "manifest", "error_type"]
SPLITS = ["train", "val", "test", "final"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="v5")
    parser.add_argument("--manifests", nargs="*", default=[], help="round 5 manifests whose variants are included")
    parser.add_argument("--no-round3", action="store_true", help="leave the round 3 rollouts out")
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS, help="splits to build (development builds use train val)")
    parser.add_argument("--train-origins", nargs="+", default=None, help="keep only these origins in the training split")
    parser.add_argument("--train-manifests", nargs="+", default=None,
                        help="keep only the round 3 rollouts and these manifests in the training split (validation keeps all)")
    parser.add_argument("--window", type=int, default=l5.Params.window)
    args = parser.parse_args()
    p = l5.Params(window=args.window)
    sch = cn.get_schema(SCHEMA)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (HERE / f"build_dataset_{args.name}_{stamp}.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")

    paths: list[tuple[Path, str]] = []
    if not args.no_round3:
        paths += [(q, "round3") for s in args.splits for q in sorted((NET / "4.training-round-3" / "runs" / s).glob("*/*.json"))]
    for m in args.manifests:
        paths += [(q, m) for s in args.splits for q in sorted((HERE / "runs" / m / s).glob("*/*.json"))]
    log(f"build_dataset_v5 {args.name}, {stamp}; args {vars(args)}; label params {p.record()}")

    X, Y, meta, seq_obs, seq_act, seq_offset, seq_len, traj = [], [], [], [], [], [], [], []
    offset, skipped = 0, Counter()
    for path, manifest in paths:
        run = json.loads(path.read_text())
        spec = run["spec"]
        if run.get("schema") != SCHEMA:
            raise cn.SchemaMismatch(f"{path}: schema {run.get('schema')!r}")
        if manifest == "round3":
            if run["driver"] != "router":
                skipped["round3_rules_driven"] += 1
                continue
            origin, mechanism, family_id, plan, severity = "source_round3", spec.get("plan_name", "control"), "", spec.get("plan_name", "control"), spec.get("severity")
        else:
            if not run["summary"]["setup_valid"]:
                skipped["setup_not_valid"] += 1
                continue
            origin, mechanism, family_id, plan, severity = spec["origin"], spec["family"], spec["family_id"], spec["family"], spec["level"]
        if spec["split"] == "train" and args.train_manifests and manifest != "round3" and manifest not in args.train_manifests:
            skipped["train_manifest_filtered"] += 1
            continue
        if spec["split"] == "train" and args.train_origins and origin not in args.train_origins:
            skipped["train_origin_filtered"] += 1
            continue
        windows, wmeta = l5.label_windows(run, p)
        decisions, rmeta = lv.label_rollout(run)                 # causal summaries and the v3.1 label of the same decisions
        by_index = {d.index: d for d in decisions}
        states = run["states"]
        last_live = max(i for i, e in enumerate(states) if not e.get("settle"))
        two = run["scene"] == "two"
        obs_rows, act_rows = [], []
        for i in range(last_live + 1):
            e = states[i]
            ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
            obs_rows.append(cn.build_observation(e, e["router"]["fingers"], sch, ctx))
            act_rows.append(np.asarray(e["action"]["values"], dtype=np.float32) if "action" in e else np.zeros(cn.N_ACTION_VALUES, np.float32))
        seq_obs.append(np.stack(obs_rows))
        seq_act.append(np.stack(act_rows))
        seq_offset.append(offset)
        seq_len.append(last_live + 1)
        offset += last_live + 1
        rid = run["id"] if manifest == "round3" else f"{manifest}/{run['id']}"
        traj.append({"index": len(traj), "id": rid, "split": spec["split"], "origin": origin, "mechanism": mechanism, "family_id": family_id,
                     "kind": run["scene"], "episodes": spec["episodes"], "manifest": manifest, "stop_reason": wmeta["stop_reason"],
                     "stable_success": wmeta["stable_success"], "n_windows": wmeta["n_windows"], "n_positive": wmeta["n_positive"],
                     "n_negative": wmeta["n_negative"], "n_masked": wmeta["n_masked"], "problem_categories": wmeta["problem_categories"],
                     "handover_step": run["summary"].get("handover_step", 0), "live_states": last_live + 1})
        for w in windows:
            e = states[w.index]
            r = e["router"]
            d = by_index[w.index]
            ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
            X.append(cn.build_features(e, r["fingers"], r["next_action"], r.get("movement_answers"), sch, ctx))
            lab = {"outcome": max(w.label, 0), "outcome_mask": 1 - w.mask, **d.rule, "outcome_rules": -1,
                   "yaw_target": cn.yaw_target(e["cube_rel_gripper"]["yaw_rel_sym"]), "yaw_mask": int(r["fingers"] == "open"),
                   "steps_since_progress": d.causal["steps_since_progress"], "grasp_attempts_so_far": d.causal["grasp_attempts_so_far"],
                   "steps_in_stage": d.causal["steps_in_stage"], "hold_losses_so_far": d.causal["hold_losses_so_far"],
                   "evidence_steps": w.evidence_steps, "window_len": w.length, "immediate_error": int(w.reason_class == "immediate_error"),
                   "prolonged": int(w.reason_class == "prolonged_no_progress"), "slow_recovery": w.slow_recovery,
                   "steps_to_progress": w.steps_to_progress, "history_available": w.history_available,
                   "outcome_v31": max(d.outcome, 0), "outcome_v31_mask": 1 - d.mask}
            Y.append([lab[c] for c in LABEL_COLUMNS])
            meta.append([rid, spec["split"], run["scene"], "-".join(str(x) for x in spec["episodes"]), "router", plan, str(severity), w.step, w.index,
                         r["phase"], r["fingers"], r["next_action"]["choice"], float(r["next_action"]["p"]), "router", 0, w.stage, w.ref_global_stage,
                         w.reason, w.cut_by, rmeta["outcome_class"], int(wmeta["stable_success"]), wmeta["stop_reason"], e.get("current_cube", 1),
                         w.category, mechanism, origin, family_id, manifest, w.error_type, len(traj) - 1])
    X = np.stack(X).astype(np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    cols = {c: np.asarray([m[i] for m in meta]) for i, c in enumerate(META_COLUMNS + ["seq_index"])}
    seq_obs_all, seq_act_all = np.concatenate(seq_obs).astype(np.float32), np.concatenate(seq_act).astype(np.float32)
    h = hashlib.sha256()
    for a in (X, Y, seq_obs_all, seq_act_all):
        h.update(np.ascontiguousarray(a).tobytes())
    digest = h.hexdigest()
    arrays = {"X": X, "Y": Y, "label_columns": np.asarray(LABEL_COLUMNS), "feature_names": np.asarray(sch.names), "schema": np.asarray(SCHEMA),
              "label_spec": np.asarray(l5.LABEL_SPEC_VERSION), "label_params": np.asarray(json.dumps(p.record())),
              "seq_obs": seq_obs_all, "seq_act": seq_act_all, "seq_offset": np.asarray(seq_offset, dtype=np.int64), "seq_len": np.asarray(seq_len, dtype=np.int64),
              "seq_index": cols.pop("seq_index").astype(np.int64), "yaw_gain_deg": cn.YAW_GAIN_DEG, "sha256": np.asarray(digest)}
    for c, v in cols.items():
        arrays[c] = v.astype(str) if v.dtype.kind in "OU" else v
    np.savez_compressed(HERE / f"dataset_{args.name}.npz", **arrays)

    out, mask = Y[:, 0], Y[:, 1] == 1
    summary = {"name": args.name, "generated": stamp, "label_params": p.record(), "sha256": digest, "rows": int(len(X)), "trajectories": len(traj),
               "skipped": dict(skipped), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "splits": {}, "trajectories_meta": traj}
    log(f"\n{len(traj)} trajectories, {len(X)} windows, sha256 {digest[:16]}; skipped {dict(skipped)}")
    for s in args.splits:
        sel = cols["split"] == s
        ts = [t for t in traj if t["split"] == s]
        if not ts:
            continue
        hist = Y[sel, LABEL_COLUMNS.index("history_available")]
        info = {"trajectories": len(ts), "by_origin": dict(Counter(t["origin"] for t in ts)),
                "problem_trajectories": sum(t["n_positive"] > 0 for t in ts), "windows": int(sel.sum()), "usable": int((sel & mask).sum()),
                "positive": int(out[sel & mask].sum()), "negative": int((sel & mask).sum() - out[sel & mask].sum()),
                "immediate_error": int(Y[sel, LABEL_COLUMNS.index("immediate_error")].sum()), "prolonged": int(Y[sel, LABEL_COLUMNS.index("prolonged")].sum()),
                "slow_recovery": int(Y[sel, LABEL_COLUMNS.index("slow_recovery")].sum()),
                "history_at_least_8": int((hist >= 8).sum()), "history_at_least_16": int((hist >= 16).sum()), "per_category": {}}
        for c in l5.CATEGORIES:
            cs = sel & mask & (cols["category"] == c)
            pos_ids = set(cols["rollout"][cs & (out == 1)])
            info["per_category"][c] = {"problem_trajectories": len(pos_ids),
                                       "problem_trajectories_by_origin": dict(Counter(next(t["origin"] for t in ts if t["id"] == i) for i in pos_ids)),
                                       "trajectories_with_negative": len(set(cols["rollout"][cs & (out == 0)])),
                                       "positive": int(out[cs].sum()), "negative": int(cs.sum() - out[cs].sum())}
        summary["splits"][s] = info
        log(f"{s}: trajectories {info['trajectories']} {info['by_origin']}, problem-containing {info['problem_trajectories']}, windows {info['windows']} "
            f"(usable {info['usable']}: +{info['positive']} -{info['negative']}; immediate {info['immediate_error']}, prolonged {info['prolonged']}, "
            f"slow recoveries {info['slow_recovery']}), history >= 8: {info['history_at_least_8']}, >= 16: {info['history_at_least_16']}")
        for c, v in info["per_category"].items():
            log(f"    {c:<24} problem trajectories {v['problem_trajectories']:>3} {v['problem_trajectories_by_origin']}, with negatives "
                f"{v['trajectories_with_negative']:>3}, windows +{v['positive']} -{v['negative']}")
    (HERE / f"dataset_{args.name}_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"wrote dataset_{args.name}.npz and dataset_{args.name}_summary.json")
    log_file.close()


if __name__ == "__main__":
    main()
