#!/usr/bin/env python3
"""Audit the two round 6 mechanisms on the augmented round 5 dataset: examples, runs and source families per split.

Every trajectory of the sources (``sources_v6``) is labelled with the unchanged windows of specification v5.0 and
tagged with ``mechanisms_v6``. Reported per mechanism and split:

* windows by role: problematic (with the reason class: prolonged no-progress or immediate error), acceptable,
  ambiguous, masked;
* instances (retry chains, placement episodes) with a problem and without one;
* distinct runs and distinct source families holding problematic and acceptable windows, the generator families
  (the disturbance or family names, to show that a mechanism is not one generator), and the largest share of the
  problematic windows that comes from a single run and from a single source family;
* the coverage verdict against the criteria of the README.

Development splits are listed in full. ``--held-out-counts`` adds the counts (never listings) of the round 3 test and
final rollouts, read with the same fixed rules; no detector parameter is chosen on them.

    .venv/bin/python 7.training-round-6/audit_mechanisms.py --name development
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mechanisms_v6 as mv  # noqa: E402
import sources_v6 as sv  # noqa: E402

l5 = mv.l5
MECH = {"grasp_retry": ("grasp_retry",), "placement_loop": ("placement_loop", "placement_progress")}
CRITERIA = {"train": {"runs": 30, "families": 10, "top_family_share": 0.25}, "val": {"runs": 10, "families": 5, "top_family_share": 0.25},
            "test": {"runs": 10, "families": 5, "top_family_share": 0.25}, "final": {"runs": 10, "families": 5, "top_family_share": 0.25}}


def collect(srcs: list[sv.Source], p: mv.Params, lp: l5.Params, split_map: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Window rows and instance rows of all sources (runs left out by the split map are skipped)."""
    rows, inst = [], []
    for src in srcs:
        run = sv.load(src)
        if run is None:
            continue
        d = sv.describe(run, src, split_map)
        if d["split"] is None:
            continue
        ws, meta = l5.label_windows(run, lp)
        tags, info = mv.tag_windows(run, ws, p, lp)
        for w, t in zip(ws, tags):
            rows.append({**d, "index": w.index, "step": w.step, "label": w.label, "mask": w.mask, "reason": w.reason, "reason_class": w.reason_class,
                         "error_type": w.error_type, "category": w.category, "mechanism_tag": t.mechanism, "role": t.role, "instance": t.instance,
                         "onset": t.onset, "slow_recovery": w.slow_recovery})
        for k, c in enumerate(info["chains"]):
            inst.append({**d, "mechanism": "grasp_retry", "instance": k, "attempts": c["attempts"], "recovered": c["recovered"], "failures": c["failures"],
                         "router_attempts": c["router_attempts"], "onset": c["onset"], "span": c["span"]})
        for k, e in enumerate(info["episodes"]):
            inst.append({**d, "mechanism": "placement_loop", "instance": k, "loop": e["loop"], "lifts": e["lifts"], "placed": e["placed"],
                         "onset": e["onset"], "span": [e["start"], e["end"]]})
    return rows, inst


def mechanism_of(tag: str) -> str:
    return next((m for m, tags in MECH.items() if tag in tags), "")


def stats(rows: list[dict], inst: list[dict], mech: str, split: str) -> dict:
    rs = [r for r in rows if r["split"] == split and mechanism_of(r["mechanism_tag"]) == mech]
    prob = [r for r in rs if r["role"] == "problematic"]
    acc = [r for r in rs if r["role"] == "acceptable"]
    run_prob, run_acc = Counter(r["id"] for r in prob), Counter(r["id"] for r in acc)
    fam_prob, fam_acc = Counter(r["source_family"] for r in prob), Counter(r["source_family"] for r in acc)
    origin_of = {r["source_family"]: r["origin"] for r in rs}
    ins = [i for i in inst if i["split"] == split and i["mechanism"] == mech]
    by_inst = defaultdict(list)                     # a chain, or a placement episode (in a loop or loop-free)
    for r in rs:
        by_inst[(r["id"], r["instance"])].append(r["role"])
    ins_problem = sum("problematic" in v for v in by_inst.values())
    ins_accept = sum("acceptable" in v and "problematic" not in v for v in by_inst.values())
    out = {"windows": dict(Counter(r["role"] for r in rs)), "problematic": len(prob), "acceptable": len(acc),
           "problematic_prolonged": sum(r["reason_class"] == "prolonged_no_progress" for r in prob),
           "problematic_immediate": sum(r["reason_class"] == "immediate_error" for r in prob),
           "problematic_slow_recovery": sum(r["slow_recovery"] for r in prob),
           "error_types": dict(Counter(r["error_type"] for r in prob if r["error_type"])),
           "instances_with_windows": len(by_inst), "instances_with_problem": ins_problem, "instances_acceptable_only": ins_accept,
           "runs_problematic": len(run_prob), "runs_acceptable": len(run_acc),
           "families_problematic": len(fam_prob), "families_acceptable": len(fam_acc),
           "families_problematic_by_origin": dict(Counter(origin_of[f] for f in fam_prob)),
           "generators_problematic": dict(Counter(r["generator"] for r in prob)),
           "generators_acceptable": len({r["generator"] for r in acc}),
           "top_run_share": max(run_prob.values()) / len(prob) if prob else float("nan"),
           "top_family_share": max(fam_prob.values()) / len(prob) if prob else float("nan"),
           "top_family": fam_prob.most_common(1)[0][0] if prob else "",
           "categories_problematic": dict(Counter(r["category"] for r in prob)), "categories_acceptable": dict(Counter(r["category"] for r in acc))}
    if mech == "placement_loop":
        out["acceptable_in_loop"] = sum(r["mechanism_tag"] == "placement_loop" for r in acc)
        out["acceptable_loop_free"] = sum(r["mechanism_tag"] == "placement_progress" for r in acc)
        out["episodes"] = len(ins)
        out["loop_episodes"] = sum(i["loop"] for i in ins)
        out["loop_episodes_placed"] = sum(i["loop"] and i["placed"] for i in ins)
    else:
        out["chains"] = len(ins)
        out["chains_recovered"] = sum(i["recovered"] for i in ins)
        out["failure_kinds"] = dict(Counter(f for i in ins for f in i["failures"]))
    c = CRITERIA[split]
    short = []
    if out["runs_problematic"] < c["runs"]:
        short.append(f"problematic runs {out['runs_problematic']} < {c['runs']}")
    if out["families_problematic"] < c["families"]:
        short.append(f"source families {out['families_problematic']} < {c['families']}")
    if prob and out["top_family_share"] > c["top_family_share"]:
        short.append(f"one source family holds {100 * out['top_family_share']:.0f} % of the problematic windows")
    if out["runs_acceptable"] < out["runs_problematic"]:
        short.append(f"acceptable runs {out['runs_acceptable']} < problematic runs")
    out["coverage"] = "sufficient" if not short else "insufficient: " + "; ".join(short)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="development")
    parser.add_argument("--r6-manifests", nargs="*", default=[], help="round 6 manifests to include (targeted variants)")
    parser.add_argument("--held-out-counts", action="store_true", help="add the counts of the test and final splits")
    parser.add_argument("--split-map", default=None, help="round 6 split file in splits/ (e.g. split_v6); default: the stored splits")
    args = parser.parse_args()
    p, lp = mv.Params(), l5.Params()
    split_map = sv.load_split_map(args.split_map)
    if split_map is None:
        rows, inst = collect(sv.sources(["train", "val"], r6_manifests=args.r6_manifests), p, lp)
        held_rows, held_inst = ([], [])
        if args.held_out_counts:
            held_rows, held_inst = collect(sv.sources(["test", "final"], r5_manifests=[], r6_manifests=args.r6_manifests), p, lp)
    else:                      # every trajectory of the three moving pools follows its episodes; the final pool keeps its split
        all_rows, all_inst = collect(sv.sources(["train", "val", "test"] + (["final"] if args.held_out_counts else []), r6_manifests=args.r6_manifests),
                                     p, lp, split_map)
        rows, inst = [r for r in all_rows if r["split"] in ("train", "val")], [i for i in all_inst if i["split"] in ("train", "val")]
        held_rows, held_inst = [r for r in all_rows if r["split"] in ("test", "final")], [i for i in all_inst if i["split"] in ("test", "final")]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {"name": args.name, "generated": stamp, "mechanism_params": p.record(), "label_params": lp.record(), "criteria": CRITERIA,
              "r6_manifests": args.r6_manifests, "split_map": args.split_map, "development": {}, "held_out_counts": {}}
    L = [f"# Mechanism audit `{args.name}` ({stamp})", "",
         f"Sources: round 3 router-driven rollouts and the round 5 manifests {', '.join(sv.R5_MANIFESTS)}"
         + (f", round 6 manifests {', '.join(args.r6_manifests)}" if args.r6_manifests else "") + f"; {len({r['id'] for r in rows})} development "
         f"trajectories with windows. Splits: {'round 6 map ' + args.split_map + ' (runs whose episodes fall apart left out)' if args.split_map else 'as stored'}. "
         f"Detector parameters {json.dumps(p.record())}. Labels: specification {l5.LABEL_SPEC_VERSION}, unchanged.", ""]
    for mech in MECH:
        L += [f"## {mech}", "",
              "| Split | Problematic windows (prolonged / immediate; slow recoveries) | Acceptable windows | Ambiguous | Masked | Instances with a problem / acceptable only | "
              "Runs problematic / acceptable | Source families problematic / acceptable | Generators (problematic) | Top run / top family share | Coverage |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for split in ("train", "val"):
            s = stats(rows, inst, mech, split)
            result["development"].setdefault(mech, {})[split] = s
            acc = f"{s['acceptable']}" + (f" ({s['acceptable_in_loop']} in a loop, {s['acceptable_loop_free']} loop-free)" if mech == "placement_loop" else "")
            fam_o = ", ".join(f"{k} {v}" for k, v in sorted(s["families_problematic_by_origin"].items()))
            L.append(f"| {split} | {s['problematic']} ({s['problematic_prolonged']} / {s['problematic_immediate']}; {s['problematic_slow_recovery']}) | {acc} | "
                     f"{s['windows'].get('ambiguous', 0)} | {s['windows'].get('masked', 0)} | {s['instances_with_problem']} / {s['instances_acceptable_only']} | "
                     f"{s['runs_problematic']} / {s['runs_acceptable']} | {s['families_problematic']} ({fam_o}) / {s['families_acceptable']} | "
                     f"{len(s['generators_problematic'])} | {100 * s['top_run_share']:.0f} % / {100 * s['top_family_share']:.0f} % | {s['coverage']} |")
        L.append("")
        for split in ("train", "val"):
            s = result["development"][mech][split]
            if mech == "grasp_retry":
                L.append(f"* {split}: {s['chains']} retry chains, {s['chains_recovered']} recovered; failure kinds {json.dumps(s['failure_kinds'])}; "
                         f"error types of the problematic windows {json.dumps(s['error_types'])}")
            else:
                L.append(f"* {split}: {s['episodes']} placement episodes, {s['loop_episodes']} with a loop ({s['loop_episodes_placed']} of them placed in the end); "
                         f"error types of the problematic windows {json.dumps(s['error_types'])}")
            L.append(f"  categories (problematic) {json.dumps(s['categories_problematic'])}; categories (acceptable) {json.dumps(s['categories_acceptable'])}")
            L.append(f"  problematic windows per generator: {', '.join(f'{k} {v}' for k, v in sorted(s['generators_problematic'].items(), key=lambda kv: -kv[1]))}; "
                     f"largest source family {s['top_family']}")
        L.append("")
    L += ["## Yield per generator (development splits; runs with problematic windows / runs)", "",
          "| Generator | Runs train / val | grasp_retry problematic runs train / val | placement_loop problematic runs train / val |", "|---|---|---|---|"]
    gens = sorted({r["generator"] for r in rows})
    yield_rows = {}
    for g in gens:
        y = {}
        for split in ("train", "val"):
            ids = {r["id"] for r in rows if r["generator"] == g and r["split"] == split}
            y[split] = {"runs": len(ids), **{m: len({r["id"] for r in rows if r["generator"] == g and r["split"] == split and r["role"] == "problematic"
                                                    and mechanism_of(r["mechanism_tag"]) == m}) for m in MECH}}
        yield_rows[g] = y
        if not g.startswith("round3:"):
            L.append(f"| {g} | {y['train']['runs']} / {y['val']['runs']} | {y['train']['grasp_retry']} / {y['val']['grasp_retry']} | "
                     f"{y['train']['placement_loop']} / {y['val']['placement_loop']} |")
    r3 = {s: {k: sum(v[s][k] for g, v in yield_rows.items() if g.startswith("round3:")) for k in ("runs", *MECH)} for s in ("train", "val")}
    L += [f"| round 3 rollouts (all plans) | {r3['train']['runs']} / {r3['val']['runs']} | {r3['train']['grasp_retry']} / {r3['val']['grasp_retry']} | "
          f"{r3['train']['placement_loop']} / {r3['val']['placement_loop']} |", ""]
    result["yield_per_generator"] = yield_rows
    L += ["## Windows outside both mechanisms", ""]
    for split in ("train", "val"):
        rs = [r for r in rows if r["split"] == split and mechanism_of(r["mechanism_tag"]) == ""] + \
             [r for r in rows if r["split"] == split and r["role"] == "other" and r["mechanism_tag"] == "placement_progress"]
        pos = [r for r in rs if r["label"] == 1]
        L.append(f"* {split}: {len(rs)} windows, {len(pos)} positive (categories {json.dumps(dict(Counter(r['category'] for r in pos)))}); "
                 "kept in the dataset, outside the round 6 rows")
        result["development"].setdefault("outside", {})[split] = {"windows": len(rs), "positive": len(pos), "categories": dict(Counter(r["category"] for r in pos))}
    if args.held_out_counts:
        L += ["", "## Held-out counts (test and final splits; counts only)", "",
              "| Mechanism | Split | Problematic windows | Acceptable windows | Ambiguous | Runs problematic / acceptable | Source families problematic | Coverage |",
              "|---|---|---|---|---|---|---|---|"]
        for mech in MECH:
            for split in ("test", "final"):
                s = stats(held_rows, held_inst, mech, split)
                result["held_out_counts"].setdefault(mech, {})[split] = {k: s[k] for k in ("problematic", "acceptable", "runs_problematic", "runs_acceptable",
                                                                                             "families_problematic", "coverage")}
                L.append(f"| {mech} | {split} | {s['problematic']} | {s['acceptable']} | {s['windows'].get('ambiguous', 0)} | {s['runs_problematic']} / "
                         f"{s['runs_acceptable']} | {s['families_problematic']} | {s['coverage']} |")
    out = HERE / "audit"
    out.mkdir(exist_ok=True)
    (out / f"audit_{args.name}.md").write_text("\n".join(L) + "\n")
    (out / f"audit_{args.name}.json").write_text(json.dumps(result, indent=1))
    dev_ids = {r["id"] for r in rows}
    listing = [{k: i[k] for k in ("id", "split", "origin", "generator", "source_family", "mechanism", "instance", "onset", "span")}
               | {k: i[k] for k in ("attempts", "recovered", "failures", "loop", "lifts", "placed") if k in i} for i in inst if i["id"] in dev_ids]
    (out / f"instances_{args.name}.json").write_text(json.dumps(listing, indent=1))
    print("\n".join(L))
    print(f"\nwrote audit/audit_{args.name}.md, .json and instances_{args.name}.json")


if __name__ == "__main__":
    main()
