"""Build the round 3 dataset: one row per decision point of the generated rollouts, plus the step sequences of round 4.

Reads every rollout JSON under ``runs/<split>/<id>/`` (``generate_rollouts.py``), labels it with ``labels_v3.py`` and
writes ``dataset_<name>.npz``, ``dataset_<name>.csv`` (rows only), ``dataset_<name>_summary.json`` and a log.

Per decision point (a step where the router answered and the loop was still live):

* ``X``: the 71 features of schema ``v3`` (``confidence_net.build_features``: the state block, the task context and the
  router's proposal with its probabilities), unscaled;
* labels (``Y``, columns in ``label_columns``): the outcome target ``outcome`` with ``outcome_mask`` (1 = usable), the
  rule-disagreement family ``rule_flag``, ``rule_na_wrong``, ``rule_axes_wrong``, ``rule_sign_wrong``, ``rule_overshoot``,
  ``rule_short``, ``rule_any_wrong``, the rules-continuation outcome ``outcome_rules`` (-1 when not available), the yaw
  target and mask, and the causal summaries of the hand-designed history baseline;
* metadata: rollout id, split, scene kind, episodes, driver, plan, severity, step, rule phase, finger state, router answer
  and probability, executed-by, stage, outcome reason, rollout outcome class, stable success;
* sequences: per rollout the observation block (31 features) and the executed OGBench action of every live step, with
  offsets, so that the history network builds its windows inside one rollout only.

The split of a row is the split of its rollout in the manifest (episode pools of round 1, two-cube scenes inside one
pool). No scaler, class weight or threshold is computed here: that happens at training time on the training rows only.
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
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import confidence_net as cn  # noqa: E402
import labels_v3 as lv  # noqa: E402

SCHEMA = "v3"
LABEL_COLUMNS = ["outcome", "outcome_mask", "rule_flag", "rule_na_wrong", "rule_axes_wrong", "rule_sign_wrong", "rule_overshoot", "rule_short",
                 "rule_any_wrong", "outcome_rules", "yaw_target", "yaw_mask", "steps_since_progress", "grasp_attempts_so_far", "steps_in_stage",
                 "hold_losses_so_far", "evidence_steps", "window_len"]
META_COLUMNS = ["rollout", "split", "kind", "episodes", "driver", "plan", "severity", "step", "index", "phase", "fingers", "router_action",
                "router_p", "executed_by", "injection_active", "stage", "global_stage", "outcome_reason", "window_cut_by", "outcome_class",
                "stable_success", "stop_reason", "cube"]


def sha256_of(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, nargs="+", default=[HERE / "runs"])
    parser.add_argument("--name", default="v3")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument("--horizon", type=int, default=lv.Params.horizon)
    parser.add_argument("--min-terminal", type=int, default=lv.Params.min_terminal)
    parser.add_argument("--progress-reference", default=lv.Params.progress_reference, choices=["record", "decision"],
                        help="record: spec v3.1 (best stage and measures since the last reset); decision: spec v3.0")
    parser.add_argument("--splits", nargs="+", default=None, help="keep only these splits (default: all found)")
    args = parser.parse_args()
    params = lv.Params(horizon=args.horizon, min_terminal=args.min_terminal, progress_reference=args.progress_reference)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = (args.out_dir / f"build_dataset_{args.name}_{stamp}.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"build_dataset_v3 {args.name}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")
    log(f"label params: {params.record()}")
    sch = cn.get_schema(SCHEMA)
    paths = sorted(p for d in args.runs_dir for p in d.glob("*/*/*.json") if not p.name.endswith("_replay.json"))
    X, Y, meta = [], [], []
    seq_obs, seq_act, seq_offset, seq_len, rollouts_meta = [], [], [], [], []
    provenance: dict = {}
    offset = 0
    for ri, p in enumerate(paths):
        run = json.loads(p.read_text())
        spec = run["spec"]
        if args.splits and spec["split"] not in args.splits:
            continue
        if run.get("schema") != SCHEMA:
            raise cn.SchemaMismatch(f"{p}: rollout schema {run.get('schema')!r}, builder schema {SCHEMA!r}")
        decisions, rmeta = lv.label_rollout(run, params)
        states = run["states"]
        last_live = max(i for i, e in enumerate(states) if not e.get("settle"))
        two = run["scene"] == "two"
        if not provenance:
            provenance = {"router_model": run.get("router_model"), "question_wording": run.get("question_wording"), "rule_margin": run.get("rule_margin"),
                          "geometry": run.get("geometry"), "yaw_option": run.get("yaw_option"), "schema": sch.record()}
        # sequences of the live steps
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
        rollouts_meta.append({"index": len(rollouts_meta), "id": run["id"], "split": spec["split"], "kind": run["scene"], "episodes": spec["episodes"],
                              "driver": run["driver"], "plan": spec.get("plan_name", "+".join(spec.get("plan", [])) or "control"),
                              "severity": spec.get("severity"), "steps": run["summary"]["steps"], "live_states": last_live + 1, **rmeta})
        seq_index = len(rollouts_meta) - 1
        for d in decisions:
            e = states[d.index]
            r = e["router"]
            ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
            X.append(cn.build_features(e, r["fingers"], r["next_action"], r.get("movement_answers"), sch, ctx))
            lab = {"outcome": max(d.outcome, 0), "outcome_mask": 1 - d.mask, **d.rule, "outcome_rules": d.outcome_rules,
                   "yaw_target": cn.yaw_target(e["cube_rel_gripper"]["yaw_rel_sym"]), "yaw_mask": int(r["fingers"] == "open"),
                   "steps_since_progress": d.causal["steps_since_progress"], "grasp_attempts_so_far": d.causal["grasp_attempts_so_far"],
                   "steps_in_stage": d.causal["steps_in_stage"], "hold_losses_so_far": d.causal["hold_losses_so_far"],
                   "evidence_steps": d.evidence_steps, "window_len": d.window_len}
            Y.append([lab[c] for c in LABEL_COLUMNS])
            meta.append([run["id"], spec["split"], run["scene"], "-".join(str(x) for x in spec["episodes"]), run["driver"],
                         rollouts_meta[-1]["plan"], spec.get("severity"), d.step, d.index, r["phase"], r["fingers"], r["next_action"]["choice"],
                         float(r["next_action"]["p"]), d.executed_by, int(d.executed_by == "injection"), d.stage, d.global_stage, d.reason,
                         d.window_cut_by, rmeta["outcome_class"], int(rmeta["stable_success"]), rmeta["stop_reason"], e.get("current_cube", 1)])
            meta[-1] += [seq_index]
        log(f"{run['id']:<12} {run['scene']:<6} ep {str(spec['episodes']):<10} {run['driver']:<6} {rollouts_meta[-1]['plan']:<28} {rmeta['outcome_class']:<24} "
            f"decisions {rmeta['n_decisions']:>3} pos {rmeta['n_positive']:>3} neg {rmeta['n_negative']:>3} masked {rmeta['n_masked']:>3}")
    if not X:
        raise SystemExit("no decision rows found")
    X = np.stack(X).astype(np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    meta_df = pd.DataFrame(meta, columns=META_COLUMNS + ["seq_index"])
    df = pd.concat([meta_df, pd.DataFrame(Y, columns=LABEL_COLUMNS), pd.DataFrame(X, columns=sch.names)], axis=1)
    seq_obs_all, seq_act_all = np.concatenate(seq_obs).astype(np.float32), np.concatenate(seq_act).astype(np.float32)
    digest = sha256_of(X, Y, seq_obs_all, seq_act_all)
    out_npz = args.out_dir / f"dataset_{args.name}.npz"
    arrays = {"X": X, "Y": Y, "label_columns": np.asarray(LABEL_COLUMNS), "feature_names": np.asarray(sch.names), "schema": np.asarray(SCHEMA),
              "label_spec": np.asarray(lv.LABEL_SPEC_VERSION), "label_params": np.asarray(json.dumps(params.record())),
              "seq_obs": seq_obs_all, "seq_act": seq_act_all, "seq_offset": np.asarray(seq_offset, dtype=np.int64), "seq_len": np.asarray(seq_len, dtype=np.int64),
              "seq_index": meta_df["seq_index"].to_numpy().astype(np.int64), "yaw_gain_deg": cn.YAW_GAIN_DEG, "sha256": np.asarray(digest)}
    for c in META_COLUMNS:
        col = meta_df[c].to_numpy()
        arrays[c] = col.astype(str) if col.dtype == object else col
    np.savez_compressed(out_npz, **arrays)
    df.to_csv(args.out_dir / f"dataset_{args.name}.csv", index=False)

    summary: dict = {"name": args.name, "generated": stamp, "schema": sch.record(), "label_spec": lv.LABEL_SPEC_VERSION, "label_params": params.record(),
                     "provenance": provenance, "runs_dirs": [str(d) for d in args.runs_dir], "rollouts": len(rollouts_meta), "rows": int(len(df)),
                     "sha256": digest, "splits": {}, "rollouts_meta": rollouts_meta}
    log(f"\n{len(rollouts_meta)} rollouts, {len(df)} decision rows, {sch.n} features, sha256 {digest[:16]}")
    log(f"{'split':<6} {'rollouts':>8} {'rows':>6} {'usable':>6} {'pos':>5} {'neg':>5} {'masked':>6} {'rule_flag':>9} {'short':>6} {'router_exec':>11} {'two':>4}")
    for s in sorted(set(df["split"]), key=lambda x: ["train", "val", "test", "final"].index(x) if x in ("train", "val", "test", "final") else 9):
        d = df[df["split"] == s]
        rm = [r for r in rollouts_meta if r["split"] == s]
        usable = d[d["outcome_mask"] == 1]
        summary["splits"][s] = {"rollouts": len(rm), "rows": int(len(d)), "usable": int(len(usable)), "positives": int(usable["outcome"].sum()),
                                "negatives": int(len(usable) - usable["outcome"].sum()), "masked": int(len(d) - len(usable)),
                                "rule_flag": int(d["rule_flag"].sum()), "rule_short": int(d["rule_short"].sum()),
                                "router_executed": int((d["executed_by"] == "router").sum()), "two_cube_rows": int((d["kind"] == "two").sum()),
                                "outcome_classes": dict(Counter(r["outcome_class"] for r in rm)), "reasons": dict(Counter(d["outcome_reason"].str.split(":").str[0])),
                                "positives_by_stage": {int(k): int(v) for k, v in usable[usable["outcome"] == 1].groupby("stage").size().items()},
                                "rows_per_rollout": {"min": int(d.groupby("rollout").size().min()), "median": float(d.groupby("rollout").size().median()),
                                                     "max": int(d.groupby("rollout").size().max())},
                                "episodes": sorted(set(int(x) for e in d["episodes"] for x in e.split("-")))}
        ss = summary["splits"][s]
        log(f"{s:<6} {ss['rollouts']:>8} {ss['rows']:>6} {ss['usable']:>6} {ss['positives']:>5} {ss['negatives']:>5} {ss['masked']:>6} {ss['rule_flag']:>9} "
            f"{ss['rule_short']:>6} {ss['router_executed']:>11} {ss['two_cube_rows']:>4}")
    log("\noutcome reasons (all rows): " + json.dumps(dict(Counter(df["outcome_reason"].str.split(":").str[0]))))
    log("rule flag vs outcome on usable router-executed rows: " + json.dumps(
        {f"rule{int(a)}_outcome{int(b)}": int(v) for (a, b), v in df[(df["outcome_mask"] == 1) & (df["executed_by"] == "router")].groupby(["rule_flag", "outcome"]).size().items()}))
    (args.out_dir / f"dataset_{args.name}_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"\nwrote {out_npz.name}, dataset_{args.name}.csv, dataset_{args.name}_summary.json")
    log_file.close()


if __name__ == "__main__":
    main()
