"""Build the feature table of the confidence network.

One row per in-scope step that the router answered. Three sources are joined on (episode, step):

* the router answers: per-step JSON files written by the stage 8 replay script (``rows.flat``), which hold
  the chosen action, its nine probabilities, the movement answers with their probabilities and the verdicts
  against the rules (next action, axes, signs, step sizes);
* the stage 8 records of the episode (``episode-<id>_steps.json``): the rule finger state, the phase label,
  the expected move and the expert's action;
* the perception JSON of the episode: the unrounded state (metres, radians) that the features are built from.

Labels per row (see ``confidence_net.labels_from_score``): ``flag`` = next action wrong, or axes wrong, or
sign wrong, or a step past the remaining distance (option A); ``short`` and ``any_wrong`` for reporting;
``yaw_target`` = the geometric yaw command and ``yaw_mask`` = fingers open.

Splits are by episode (steps of one episode are consecutive and similar):
  full   train: episodes 0 to 41 and 71 to 89; val: 42 to 50 and 90 to 97; test: 51 to 70.
         Episodes 98 to 100 are never used: they are the new episodes of the stage 10 closed loop.
  smoke  train: 42 and 51 to 62; val: 63 to 66; test: 67 to 70 (a pipeline check on the test chunk alone).

Outputs, next to this script: dataset_<name>.npz, dataset_<name>.csv, dataset_<name>_summary.json and a log.

Example:
    .venv/bin/python 1.dataset/build_dataset.py --name v1 --split full --replay 1.dataset/router/replay_*.json
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import confidence_net as cn  # noqa: E402

PERCEPTION = cn.ROOT / "experiments/4.test-scripts/2.episode-to-3dperception-convertion/outputs/cube_single_expert"
SPLITS = {
    "full": {"train": list(range(0, 42)) + list(range(71, 90)), "val": list(range(42, 51)) + list(range(90, 98)),
             "test": list(range(51, 71))},
    "smoke": {"train": [42] + list(range(51, 63)), "val": list(range(63, 67)), "test": list(range(67, 71))},
}
META_COLUMNS = ["episode", "step", "split", "phase", "fingers", "transitional", "router_action", "router_p",
                "remaining_min_cm", "expert_dyaw"]
LABEL_COLUMNS = ["flag", "any_wrong", "na_wrong", "axes_wrong", "sign_wrong", "overshoot", "short", "yaw_target", "yaw_mask"]


def find_records(folders: list[Path]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for folder in folders:
        for p in sorted(folder.glob("episode-*_steps.json")):
            ep = int(p.name.split("-")[1].split("_")[0])
            out.setdefault(ep, p)
    return out


def perception_states(episode: int) -> list[dict]:
    paths = glob.glob(str(PERCEPTION / f"*_episode-{episode}_steps-0-201" / "*.json"))
    if len(paths) != 1:
        raise FileNotFoundError(f"perception JSON of episode {episode}: {paths}")
    return json.loads(Path(paths[0]).read_text())["states"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", nargs="+", type=Path, required=True, help="replay JSON files (later files override earlier rows)")
    parser.add_argument("--records", nargs="+", type=Path,
                        default=[cn.STAGE8, cn.STAGE8 / "holdout", HERE / "records"], help="folders with episode-<id>_steps.json")
    parser.add_argument("--split", default="full", choices=list(SPLITS))
    parser.add_argument("--name", default="v1")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (args.out_dir / f"build_dataset_{args.name}_{stamp}.log").open("w")

    def log(line: str = "") -> None:
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"build_dataset {args.name}, split {args.split}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"args: {vars(args)}")

    # router rows, keyed by (episode, step); a later file overrides an earlier one
    rows: dict[tuple[int, int], dict] = {}
    for p in args.replay:
        data = json.loads(p.read_text())
        n = 0
        for r in data["rows"]["flat"]:
            rows[(r["episode"], r["step"])] = r
            n += 1
        log(f"replay {p.name}: {n} rows, episodes {sorted(set(r['episode'] for r in data['rows']['flat']))}")
    episode_of_split = {ep: s for s, eps in SPLITS[args.split].items() for ep in eps}
    kept = {k: r for k, r in rows.items() if k[0] in episode_of_split}
    dropped = sorted(set(k[0] for k in rows) - set(episode_of_split))
    log(f"{len(rows)} rows, {len(kept)} in the split, episodes without a split dropped: {dropped}")

    records_of = find_records(args.records)
    X, labels, meta = [], [], []
    by_episode: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for (ep, step), r in kept.items():
        by_episode[ep].append((step, r))
    for ep in sorted(by_episode):
        recs = {r["step"]: r for r in json.loads(records_of[ep].read_text())["records"]}
        states = perception_states(ep)
        for step, r in sorted(by_episode[ep]):
            rec, state = recs[step], states[step]
            assert rec["in_scope"] and rec["phase"] == r["phase"], (ep, step)
            next_action = {"choice": r["action"], "probabilities": r["probabilities"]["q"]}
            X.append(cn.build_features(state, rec["fingers"], next_action, r["movement_answers"]))
            lab = cn.labels_from_score(r["ok"], r["movement"])
            lab["yaw_target"] = cn.yaw_target(state["cube_rel_gripper"]["yaw_rel_sym"])
            lab["yaw_mask"] = int(rec["fingers"] == "open")
            labels.append([lab[c] for c in LABEL_COLUMNS])
            m = rec["expected_move"]
            remaining = min(m["remaining_cm"].values()) if m and m.get("remaining_cm") else -1
            meta.append([ep, step, episode_of_split[ep], rec["phase"], rec["fingers"], int(rec["transitional"]),
                         r["action"], float(r["p"]), remaining, float(rec["expert"]["values"][3])])

    X = np.stack(X)
    Y = np.asarray(labels, dtype=np.float32)
    meta_df = pd.DataFrame(meta, columns=META_COLUMNS)
    df = pd.concat([meta_df, pd.DataFrame(Y, columns=LABEL_COLUMNS), pd.DataFrame(X, columns=cn.FEATURE_NAMES)], axis=1)
    out_npz = args.out_dir / f"dataset_{args.name}.npz"
    np.savez_compressed(out_npz, X=X, Y=Y, label_columns=np.asarray(LABEL_COLUMNS), feature_names=np.asarray(cn.FEATURE_NAMES),
                        episode=meta_df["episode"].to_numpy(), step=meta_df["step"].to_numpy(),
                        split=meta_df["split"].to_numpy().astype(str), phase=meta_df["phase"].to_numpy().astype(str),
                        fingers=meta_df["fingers"].to_numpy().astype(str), router_action=meta_df["router_action"].to_numpy().astype(str),
                        router_p=meta_df["router_p"].to_numpy(), remaining_min_cm=meta_df["remaining_min_cm"].to_numpy(),
                        expert_dyaw=meta_df["expert_dyaw"].to_numpy(), yaw_gain_deg=cn.YAW_GAIN_DEG)
    df.to_csv(args.out_dir / f"dataset_{args.name}.csv", index=False)

    # summary
    summary: dict = {"name": args.name, "split": args.split, "generated": stamp, "rows": int(len(df)), "n_features": cn.N_FEATURES,
                     "yaw_gain_deg": cn.YAW_GAIN_DEG, "replay_files": [str(p) for p in args.replay], "splits": {}}
    log(f"\n{len(df)} rows, {cn.N_FEATURES} features")
    log(f"{'split':<6} {'episodes':>8} {'steps':>6} {'flag':>5} {'na':>4} {'axes':>5} {'sign':>5} {'over':>5} {'short':>6} {'any':>5} {'yaw_mask':>9}")
    for s in ("train", "val", "test"):
        d = df[df["split"] == s]
        if d.empty:
            continue
        counts = {c: int(d[c].sum()) for c in ("flag", "na_wrong", "axes_wrong", "sign_wrong", "overshoot", "short", "any_wrong", "yaw_mask")}
        summary["splits"][s] = {"episodes": sorted(int(e) for e in d["episode"].unique()), "steps": int(len(d)), **counts,
                                "flag_rows": [{"episode": int(r.episode), "step": int(r.step), "phase": r.phase, "router_action": r.router_action,
                                               "router_p": round(float(r.router_p), 3)} for r in d[d["flag"] == 1].itertuples()],
                                "phases": dict(Counter(d["phase"]))}
        log(f"{s:<6} {len(d['episode'].unique()):>8} {len(d):>6} {counts['flag']:>5} {counts['na_wrong']:>4} {counts['axes_wrong']:>5} "
            f"{counts['sign_wrong']:>5} {counts['overshoot']:>5} {counts['short']:>6} {counts['any_wrong']:>5} {counts['yaw_mask']:>9}")
    log("\nflag rows:")
    for s, info in summary["splits"].items():
        for fr in info["flag_rows"]:
            log(f"  {s:<6} episode {fr['episode']:>3} step {fr['step']:>3}  rules {fr['phase']!r:<34} router {fr['router_action']!r} p={fr['router_p']}")
    (args.out_dir / f"dataset_{args.name}_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"\nwrote {out_npz.name}, dataset_{args.name}.csv, dataset_{args.name}_summary.json")
    log_file.close()


if __name__ == "__main__":
    main()
