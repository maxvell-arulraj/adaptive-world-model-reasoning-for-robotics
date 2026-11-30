#!/usr/bin/env python3
"""Build a round 6 dataset: the windows of specification v5.0 under the round 6 split, with the mechanism roles.

Rows are built exactly as in ``6.training-round-5/build_dataset_v5.py`` (same features of schema v3 at the first step
of each window, same label columns, same full step sequences ``seq_obs`` / ``seq_act`` for the GRU histories), so
``train_r3.py`` reads the file unchanged. Round 6 changes three things only:

* the split of every trajectory is the round 6 split of its episodes (``--split-map``, ``splits/split_v6.json``);
  runs whose episodes fall in different splits are left out;
* every window carries its mechanism tag and role (``mechanisms_v6``: ``mechanism_v6``, ``role_v6``, ``instance_v6``,
  ``onset_v6``);
* ``outcome_mask`` is 1 only for the round 6 rows: windows of the selected mechanisms (``--mechanisms``) in the role
  ``problematic`` or ``acceptable``. Every other window stays in the file with its v5.0 label and its v5.0 mask in
  ``outcome_mask_v5`` (for side measures), outside training and threshold selection. Both networks therefore see the
  identical examples.

    .venv/bin/python 7.training-round-6/build_dataset_v6.py --name v6_grasp --mechanisms grasp_retry --splits train val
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
import audit_mechanisms as am  # noqa: E402
import confidence_net as cn  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v6 as sv  # noqa: E402

l5 = mv.l5
lv = l5.lv
SCHEMA = "v3"
LABEL_COLUMNS = ["outcome", "outcome_mask", "rule_flag", "rule_na_wrong", "rule_axes_wrong", "rule_sign_wrong", "rule_overshoot", "rule_short",
                 "rule_any_wrong", "outcome_rules", "yaw_target", "yaw_mask", "steps_since_progress", "grasp_attempts_so_far", "steps_in_stage",
                 "hold_losses_so_far", "evidence_steps", "window_len", "immediate_error", "prolonged", "slow_recovery", "steps_to_progress",
                 "history_available", "outcome_v31", "outcome_v31_mask", "outcome_mask_v5", "instance_v6", "onset_v6"]
META_COLUMNS = ["rollout", "split", "kind", "episodes", "driver", "plan", "severity", "step", "index", "phase", "fingers", "router_action",
                "router_p", "executed_by", "injection_active", "stage", "global_stage", "outcome_reason", "window_cut_by", "outcome_class",
                "stable_success", "stop_reason", "cube", "category", "mechanism", "origin", "family_id", "manifest", "error_type",
                "mechanism_v6", "role_v6", "split_stored", "generator"]
ROW_ROLES = ("problematic", "acceptable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--mechanisms", nargs="+", required=True, choices=list(am.MECH), help="mechanisms whose problematic and acceptable windows are the rows")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test", "final"],
                        help="splits written (development builds: train val; the held-out splits only for the held-out evaluation)")
    parser.add_argument("--split-map", default="split_v6")
    parser.add_argument("--r6-manifests", nargs="*", default=[])
    args = parser.parse_args()
    p, mp = l5.Params(), mv.Params()
    sch = cn.get_schema(SCHEMA)
    split_map = sv.load_split_map(args.split_map)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (HERE / f"build_dataset_{args.name}_{stamp}.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")

    stored = ["train", "val", "test"] + (["final"] if "final" in args.splits else [])
    srcs = sv.sources(stored, r6_manifests=args.r6_manifests)
    log(f"build_dataset_v6 {args.name}, {stamp}; args {vars(args)}; label params {p.record()}; mechanism params {mp.record()}")

    X, Y, meta, seq_obs, seq_act, seq_offset, seq_len, traj = [], [], [], [], [], [], [], []
    offset, skipped = 0, Counter()
    for src in srcs:
        run = sv.load(src)
        if run is None:
            skipped["no_router_window_by_construction"] += 1
            continue
        if run.get("schema") != SCHEMA:
            raise cn.SchemaMismatch(f"{src.path}: schema {run.get('schema')!r}")
        d = sv.describe(run, src, split_map)
        if d["split"] is None:
            skipped["episodes_in_different_splits"] += 1
            continue
        if d["split"] not in args.splits:
            continue
        spec = run["spec"]
        if src.manifest == "round3":
            mechanism, family_id, plan, severity = spec.get("plan_name", "control"), "", spec.get("plan_name", "control"), spec.get("severity")
        else:
            mechanism, family_id, plan, severity = spec["family"], spec["family_id"], spec["family"], spec["level"]
        windows, wmeta = l5.label_windows(run, p)
        tags, info = mv.tag_windows(run, windows, mp, p)
        decisions, rmeta = lv.label_rollout(run)
        by_index = {dd.index: dd for dd in decisions}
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
        rid = d["id"]
        traj.append({"index": len(traj), "id": rid, "split": d["split"], "split_stored": d["split_stored"], "origin": d["origin"], "generator": d["generator"],
                     "source_family": d["source_family"], "kind": run["scene"], "episodes": spec["episodes"], "manifest": src.manifest,
                     "stop_reason": wmeta["stop_reason"], "stable_success": wmeta["stable_success"], "n_windows": wmeta["n_windows"],
                     "chains": info["chains"], "episodes_placement": info["episodes"], "live_states": last_live + 1})
        for w, t in zip(windows, tags):
            e = states[w.index]
            r = e["router"]
            dd = by_index[w.index]
            ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
            X.append(cn.build_features(e, r["fingers"], r["next_action"], r.get("movement_answers"), sch, ctx))
            row = am.mechanism_of(t.mechanism) in args.mechanisms and t.role in ROW_ROLES
            lab = {"outcome": max(w.label, 0), "outcome_mask": int(row and w.mask == 0), **dd.rule, "outcome_rules": -1,
                   "yaw_target": cn.yaw_target(e["cube_rel_gripper"]["yaw_rel_sym"]), "yaw_mask": int(r["fingers"] == "open"),
                   "steps_since_progress": dd.causal["steps_since_progress"], "grasp_attempts_so_far": dd.causal["grasp_attempts_so_far"],
                   "steps_in_stage": dd.causal["steps_in_stage"], "hold_losses_so_far": dd.causal["hold_losses_so_far"],
                   "evidence_steps": w.evidence_steps, "window_len": w.length, "immediate_error": int(w.reason_class == "immediate_error"),
                   "prolonged": int(w.reason_class == "prolonged_no_progress"), "slow_recovery": w.slow_recovery,
                   "steps_to_progress": w.steps_to_progress, "history_available": w.history_available,
                   "outcome_v31": max(dd.outcome, 0), "outcome_v31_mask": 1 - dd.mask, "outcome_mask_v5": 1 - w.mask,
                   "instance_v6": t.instance, "onset_v6": t.onset}
            Y.append([lab[c] for c in LABEL_COLUMNS])
            meta.append([rid, d["split"], run["scene"], "-".join(str(x) for x in spec["episodes"]), "router", plan, str(severity), w.step, w.index,
                         r["phase"], r["fingers"], r["next_action"]["choice"], float(r["next_action"]["p"]), "router", 0, w.stage, w.ref_global_stage,
                         w.reason, w.cut_by, rmeta["outcome_class"], int(wmeta["stable_success"]), wmeta["stop_reason"], e.get("current_cube", 1),
                         w.category, mechanism, d["origin"], family_id, src.manifest, w.error_type, t.mechanism, t.role, d["split_stored"], d["generator"],
                         len(traj) - 1])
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
              "mechanism_params": np.asarray(json.dumps(mp.record())), "row_mechanisms": np.asarray(args.mechanisms),
              "seq_obs": seq_obs_all, "seq_act": seq_act_all, "seq_offset": np.asarray(seq_offset, dtype=np.int64), "seq_len": np.asarray(seq_len, dtype=np.int64),
              "seq_index": cols.pop("seq_index").astype(np.int64), "yaw_gain_deg": cn.YAW_GAIN_DEG, "sha256": np.asarray(digest)}
    for c, v in cols.items():
        arrays[c] = v.astype(str) if v.dtype.kind in "OU" else v
    np.savez_compressed(HERE / f"dataset_{args.name}.npz", **arrays)

    out, mask = Y[:, 0], Y[:, 1] == 1
    summary = {"name": args.name, "generated": stamp, "label_params": p.record(), "mechanism_params": mp.record(), "sha256": digest, "rows": int(len(X)),
               "usable_rows": int(mask.sum()), "trajectories": len(traj), "skipped": dict(skipped),
               "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "splits": {}, "trajectories_meta": traj}
    log(f"\n{len(traj)} trajectories, {len(X)} windows ({int(mask.sum())} round 6 rows), sha256 {digest[:16]}; skipped {dict(skipped)}")
    for s in args.splits:
        sel = cols["split"] == s
        if not sel.any():
            continue
        u = sel & mask
        info = {"trajectories": sum(t["split"] == s for t in traj), "windows": int(sel.sum()), "rows": int(u.sum()), "positive": int(out[u].sum()),
                "negative": int(u.sum() - out[u].sum()), "rows_by_role": dict(Counter(cols["role_v6"][u])),
                "positive_immediate": int(Y[u & (out == 1), LABEL_COLUMNS.index("immediate_error")].sum()),
                "positive_prolonged": int(Y[u & (out == 1), LABEL_COLUMNS.index("prolonged")].sum()),
                "row_trajectories": len(set(cols["rollout"][u])), "positive_trajectories": len(set(cols["rollout"][u & (out == 1)])),
                "history_at_least_8": int((Y[u, LABEL_COLUMNS.index("history_available")] >= 8).sum())}
        summary["splits"][s] = info
        log(f"{s}: trajectories {info['trajectories']}, windows {info['windows']}, round 6 rows {info['rows']} (+{info['positive']}: immediate "
            f"{info['positive_immediate']}, prolonged {info['positive_prolonged']}; -{info['negative']}) from {info['row_trajectories']} trajectories "
            f"({info['positive_trajectories']} with a positive row); rows with a history of 8 or more stored steps {info['history_at_least_8']}")
    (HERE / f"dataset_{args.name}_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"wrote dataset_{args.name}.npz and dataset_{args.name}_summary.json")
    log_file.close()


if __name__ == "__main__":
    main()
