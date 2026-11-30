"""Build the dataset of the second training round: the replay rows of round 1 plus the perturbed replays.

The rows of the base dataset (1.dataset/dataset_v1.npz) are kept as they are, with ``source`` = replay. Every
state of a perturbed run (3.training-round-2/runs/*/*.json) where the router was asked adds one row with
``source`` = perturbed: the features come from the perception dict of the state, the rule finger state and the
router's answers (the same ``build_features`` as everywhere), the labels from the verdicts against the rules
stored in the run (option A), the yaw target from the state. The split of a perturbed row follows the pool of
its episode in the full split of round 1: train-pool episodes go to train, val-pool episodes to val, and
test-pool episodes to a separate ``test_perturbed`` split, so that the replay test split of round 1 stays
what it was and the perturbed states are scored on their own.

Outputs, next to this script: dataset_<name>.npz, dataset_<name>.csv, dataset_<name>_summary.json and a log.

    .venv/bin/python 3.training-round-2/build_dataset_v2.py --name v2 --runs 3.training-round-2/runs/*/*.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "1.dataset"))
import confidence_net as cn  # noqa: E402
from build_dataset import LABEL_COLUMNS, META_COLUMNS, SPLITS  # noqa: E402

META_V2 = META_COLUMNS + ["source", "perturbation", "run"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=HERE.parent / "1.dataset" / "dataset_v1.npz")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="JSON files of the perturbed runs")
    parser.add_argument("--name", default="v2")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (args.out_dir / f"build_dataset_{args.name}_{stamp}.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"build_dataset_v2 {args.name}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")

    base = np.load(args.base, allow_pickle=False)
    base_cols = list(base["label_columns"])
    assert list(base["feature_names"]) == cn.FEATURE_NAMES and base_cols == LABEL_COLUMNS
    X = [base["X"]]
    Y = [base["Y"]]
    meta_rows = [[int(e), int(s), str(sp), str(ph), str(fi), 0, str(ra), float(rp), int(rm), float(ed), "replay", "", ""]
                 for e, s, sp, ph, fi, ra, rp, rm, ed in zip(base["episode"], base["step"], base["split"], base["phase"], base["fingers"],
                                                             base["router_action"], base["router_p"], base["remaining_min_cm"], base["expert_dyaw"])]
    log(f"base {args.base.name}: {len(base['X'])} rows")
    pool_of = {ep: s for s, eps in SPLITS["full"].items() for ep in eps}
    pool_of.update({ep: "val" for ep in range(42, 51)})
    split_name = {"train": "train", "val": "val", "test": "test_perturbed"}

    px, py, pmeta = [], [], []
    for run_path in sorted(args.runs):
        run = json.loads(run_path.read_text())
        ep = run["source"]["episode"]
        if ep not in pool_of:
            log(f"run {run_path.name}: episode {ep} has no pool, skipped")
            continue
        split = split_name[pool_of[ep]]
        n = 0
        for s in run["states"]:
            r = s.get("router") or {}
            if not s.get("labels") or not r.get("next_action"):
                continue
            x = cn.build_features(s, r["fingers"], r["next_action"], r.get("movement_answers"))
            lab = dict(s["labels"])
            lab["yaw_target"] = cn.yaw_target(s["cube_rel_gripper"]["yaw_rel_sym"])
            lab["yaw_mask"] = int(r["fingers"] == "open")
            px.append(x)
            py.append([lab[c] for c in LABEL_COLUMNS])
            m = r.get("expected_move")
            remaining = min(m["remaining_cm"].values()) if m and m.get("remaining_cm") else -1
            pmeta.append([ep, int(s["step"]), split, r["phase"], r["fingers"], int(r["transitional"]), r["next_action"]["choice"],
                          float(r["next_action"]["p"]), remaining, float("nan"), "perturbed", s.get("perturbation") or "", run_path.parent.name])
            n += 1
        log(f"run {run_path.parent.name}: episode {ep} -> {split}, {n} judged states, injections {[i['name'] + '@' + str(i['step']) for i in run['summary']['injections']]}, "
            f"flags {run['summary']['router_flag']}")
    if px:
        X.append(np.stack(px))
        Y.append(np.asarray(py, dtype=np.float32))
    X = np.concatenate(X).astype(np.float32)
    Y = np.concatenate(Y).astype(np.float32)
    meta_df = pd.DataFrame(meta_rows + pmeta, columns=META_V2)
    df = pd.concat([meta_df, pd.DataFrame(Y, columns=LABEL_COLUMNS), pd.DataFrame(X, columns=cn.FEATURE_NAMES)], axis=1)
    out_npz = args.out_dir / f"dataset_{args.name}.npz"
    np.savez_compressed(out_npz, X=X, Y=Y, label_columns=np.asarray(LABEL_COLUMNS), feature_names=np.asarray(cn.FEATURE_NAMES),
                        episode=meta_df["episode"].to_numpy(), step=meta_df["step"].to_numpy(),
                        split=meta_df["split"].to_numpy().astype(str), phase=meta_df["phase"].to_numpy().astype(str),
                        fingers=meta_df["fingers"].to_numpy().astype(str), router_action=meta_df["router_action"].to_numpy().astype(str),
                        router_p=meta_df["router_p"].to_numpy(), remaining_min_cm=meta_df["remaining_min_cm"].to_numpy(),
                        expert_dyaw=meta_df["expert_dyaw"].to_numpy(), yaw_gain_deg=cn.YAW_GAIN_DEG,
                        source=meta_df["source"].to_numpy().astype(str), perturbation=meta_df["perturbation"].to_numpy().astype(str),
                        run=meta_df["run"].to_numpy().astype(str))
    df.to_csv(args.out_dir / f"dataset_{args.name}.csv", index=False)

    summary: dict = {"name": args.name, "generated": stamp, "base": str(args.base), "runs": [str(p) for p in args.runs], "rows": int(len(df)), "splits": {}}
    log(f"\n{len(df)} rows, {cn.N_FEATURES} features")
    log(f"{'split':<15} {'source':<10} {'episodes':>8} {'steps':>6} {'flag':>5} {'na':>4} {'axes':>5} {'sign':>5} {'over':>5} {'short':>6} {'yaw_mask':>9}")
    for sp in ("train", "val", "test", "test_perturbed"):
        for src in ("replay", "perturbed"):
            d = df[(df["split"] == sp) & (df["source"] == src)]
            if d.empty:
                continue
            counts = {c: int(d[c].sum()) for c in ("flag", "na_wrong", "axes_wrong", "sign_wrong", "overshoot", "short", "any_wrong", "yaw_mask")}
            summary["splits"][f"{sp}/{src}"] = {"episodes": sorted(int(e) for e in d["episode"].unique()), "steps": int(len(d)), **counts,
                                                "fingers": dict(Counter(d["fingers"])), "perturbation_tags": dict(Counter(d["perturbation"])),
                                                "flag_by_phase": {ph: int(v) for ph, v in d.groupby("phase")["flag"].sum().items() if v}}
            log(f"{sp:<15} {src:<10} {len(d['episode'].unique()):>8} {len(d):>6} {counts['flag']:>5} {counts['na_wrong']:>4} {counts['axes_wrong']:>5} "
                f"{counts['sign_wrong']:>5} {counts['overshoot']:>5} {counts['short']:>6} {counts['yaw_mask']:>9}")
    log("\nflag rows of the perturbed source, by phase and fingers:")
    d = df[(df["source"] == "perturbed") & (df["flag"] == 1)]
    for (ph, fi, ra), v in d.groupby(["phase", "fingers", "router_action"]).size().items():
        log(f"  rules {ph!r:<34} fingers {fi:<13} router {ra!r:<34} x{v}")
    (args.out_dir / f"dataset_{args.name}_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"\nwrote {out_npz.name}, dataset_{args.name}.csv, dataset_{args.name}_summary.json")
    log_file.close()


if __name__ == "__main__":
    main()
