#!/usr/bin/env python3
"""Apply the fixed selection rule of round 7 to the trial runs and write the allocation of the main run.

The rule was fixed before the trial ran (README, "Plan"):

* a family is **kept** when at least one of its trial runs holds a problematic grasp-retry window
  (``mechanisms_v6``: a positive v5.0 window inside a retry chain of two or more attempts);
* if fewer than four families pass, the families with the most failed attempts inside retry chains (then the most
  chains, then the most valid setups) are added until four are kept, so that the main run keeps some variety;
* every kept family gets the weight ``1 + 3 x (problem runs / valid trial runs)``; the variants of each split are
  shared in proportion to the weights, with at least ``--min-per-family`` per family and split.

Output: ``manifest/selection_<name>.json`` (the allocation read by ``make_manifest_v7.py --allocation``) and ``.md``.

    .venv/bin/python 8.training-round-7/select_families.py --trial trial --name main --totals 330 165 165
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import audit_mechanisms as am  # noqa: E402
import families_v7 as fam  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v7 as sv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", default="trial")
    parser.add_argument("--name", default="main")
    parser.add_argument("--totals", type=int, nargs=3, default=[330, 165, 165], help="variants of the main run in train, val, test")
    parser.add_argument("--min-per-family", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest" / f"manifest_{args.trial}.json").read_text())
    planned = defaultdict(int)
    for v in manifest["rollouts"]:
        planned[v["family"]] += 1
    srcs = [sv.Source(p, args.trial, 7) for p in sorted((sv.R7_RUNS / args.trial / "train").glob("*/*.json"))]
    valid = defaultdict(set)
    for src in srcs:
        run = json.loads(src.path.read_text())
        if run["summary"]["setup_valid"]:
            valid[run["spec"]["family"]].add(f"{args.trial}/{run['id']}")
    rows, inst = am.collect(srcs, mv.Params(), mv.l5.Params(), sv.load_split_map(sv.SPLIT_MAP_NAME))
    st = {f: {"planned": planned[f], "valid": len(valid[f]), "problem_runs": 0, "problem_windows": 0, "acceptable_windows": 0, "chains": 0,
              "recovered_chains": 0, "failed_attempts": 0} for f in fam.FAMILIES}
    prob_ids = defaultdict(set)
    for r in rows:
        if r["mechanism_tag"] == "grasp_retry" and r["role"] == "problematic":
            prob_ids[r["generator"]].add(r["id"])
            st[r["generator"]]["problem_windows"] += 1
        if r["mechanism_tag"] == "grasp_retry" and r["role"] == "acceptable":
            st[r["generator"]]["acceptable_windows"] += 1
    for i in inst:
        if i["mechanism"] == "grasp_retry":
            st[i["generator"]]["chains"] += 1
            st[i["generator"]]["recovered_chains"] += int(i["recovered"])
            st[i["generator"]]["failed_attempts"] += len(i["failures"])
    for f in st:
        st[f]["problem_runs"] = len(prob_ids[f])
    kept = [f for f in fam.FAMILIES if st[f]["problem_runs"] >= 1]
    fallback = []
    if len(kept) < 4:                  # most failed attempts in chains first, then most chains, then most valid setups
        rest = sorted((f for f in fam.FAMILIES if f not in kept and st[f]["valid"] > 0),
                      key=lambda f: (-st[f]["failed_attempts"], -st[f]["chains"], -st[f]["valid"], f))
        fallback = rest[: 4 - len(kept)]
        kept += fallback
    weight = {f: 1 + 3 * st[f]["problem_runs"] / max(1, st[f]["valid"]) for f in kept}
    allocation = {}
    for split, total in zip(("train", "val", "test"), args.totals):
        w = sum(weight.values())
        n = {f: max(args.min_per_family, round(total * weight[f] / w)) for f in kept}
        while sum(n.values()) > total and any(v > args.min_per_family for v in n.values()):      # trim to the total, largest first
            f = max(n, key=lambda k: (n[k], k))
            n[f] -= 1
        allocation[split] = n
    out = {"trial": args.trial, "rule": "keep: at least one problem run; weight 1 + 3 x problem runs / valid runs; fallback to four by failed attempts",
           "stats": st, "kept": kept, "fallback": fallback, "weights": weight, "totals": dict(zip(("train", "val", "test"), args.totals)), "allocation": allocation}
    (HERE / "manifest" / f"selection_{args.name}.json").write_text(json.dumps(out, indent=1))
    L = [f"# Selection `{args.name}` from the trial `{args.trial}`", "", out["rule"], "",
         "| Family | Kind of bad grasp | Trial runs (valid) | Runs with a problem | Problem windows | Acceptable windows | Retry chains (recovered) | Failed attempts in chains | Kept | Weight | Main run train / val / test |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, v in st.items():
        k = f in kept
        L.append(f"| {f} | {fam.FAMILIES[f][3]} | {v['planned']} ({v['valid']}) | {v['problem_runs']} | {v['problem_windows']} | {v['acceptable_windows']} | "
                 f"{v['chains']} ({v['recovered_chains']}) | {v['failed_attempts']} | {'yes' + (' (fallback)' if f in fallback else '') if k else 'no'} | "
                 f"{weight.get(f, 0):.2f} | {' / '.join(str(allocation[s].get(f, 0)) for s in ('train', 'val', 'test'))} |")
    L += ["", f"Main run: {', '.join(f'{s} {sum(a.values())}' for s, a in allocation.items())} variants."]
    (HERE / "manifest" / f"selection_{args.name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
