#!/usr/bin/env python3
"""Summarize the generated variants of one or more round 5 manifests: conditions reached, outcomes, yield, coverage.

Reads ``runs/<manifest>/<split>/<id>/<id>.json``, labels every trajectory with ``labels_v5`` and writes
``runs/<manifest>/summary.md`` and ``summary.json`` (for several manifests: into ``coverage/<name>.{md,json}``):

* per variant (development splits only): the condition reached at the hand-over, the stop reason, the router steps, the
  windows of each class, the problem categories and the immediate errors observed;
* per mechanism: variants, valid setups, problem-containing and problem-free trajectories (the yield);
* per split and category: distinct template families (sourced and designed apart), generated variants,
  problem-containing trajectories against the target, trajectories with negative windows, windows of each class,
  slow recoveries, and windows with an intact history of 8 and 16 steps.

A trajectory is problem-containing in a category when one of its windows is positive in that category (the observed
category, which may differ from the category the family was built in). Test and final variants are counted, never listed.

    .venv/bin/python 6.training-round-5/summarize_variants.py --manifests pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels_v5 as l5  # noqa: E402

TARGET = {"train": "30-50", "val": "10", "test": "10", "final": "10"}
DEVELOPMENT = ("train", "val")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--name", default=None, help="name of the combined report (default: the manifest name when there is one)")
    args = parser.parse_args()
    p = l5.Params()
    rows, windows = [], []
    for m in args.manifests:
        for path in sorted((HERE / "runs" / m).glob("*/*/*.json")):
            run = json.loads(path.read_text())
            spec, s = run["spec"], run["summary"]
            ws, meta = l5.label_windows(run, p)
            ev = s["events"][0] if s["events"] else {}
            rows.append({"manifest": m, "id": run["id"], "split": spec["split"], "family_id": spec["family_id"], "mechanism": spec["family"],
                         "category": spec["category"], "origin": spec["origin"], "level": spec["level"], "kind": spec["kind"], "episodes": spec["episodes"],
                         "yaw": spec["yaw"], "params": spec["params"], "valid": s["setup_valid"], "stop": s["stop_reason"], "stable": s["stable_success"],
                         "handover_step": s["handover_step"], "router_steps": s["router_steps"], "reached": ev.get("reached", {}),
                         **{k: meta[k] for k in ("n_windows", "n_positive", "n_negative", "n_masked", "n_immediate_error", "n_prolonged",
                                                 "n_slow_recovery", "problem_categories", "error_types")}})
            windows += [{"id": run["id"], "split": spec["split"], "mechanism": spec["family"], **w.row()} for w in ws]

    valid = [r for r in rows if r["valid"]]
    out_name = args.name or (args.manifests[0] if len(args.manifests) == 1 else "combined")
    out_dir = HERE / "runs" / args.manifests[0] if len(args.manifests) == 1 and not args.name else HERE / "coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    L = [f"# Variants of manifest(s) {', '.join(args.manifests)}", "",
         f"Label specification {l5.LABEL_SPEC_VERSION}, window {p.window}. {len(rows)} variants, {len(valid)} with a valid setup, "
         f"{sum(r['router_steps'] for r in rows)} router steps.", "",
         "## Yield per mechanism", "",
         "| Mechanism | Built in category | Variants | Valid setups | Problem-containing | Problem-free | Stable completions | Observed problem categories | Immediate errors | Router steps (mean) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for mech in dict.fromkeys(r["mechanism"] for r in rows):
        rs = [r for r in rows if r["mechanism"] == mech]
        v = [r for r in rs if r["valid"]]
        cats = Counter(c for r in v for c in r["problem_categories"])
        errs = Counter(e for r in v for e in r["error_types"])
        L.append(f"| {mech} | {rs[0]['category']} | {len(rs)} | {len(v)} | {sum(r['n_positive'] > 0 for r in v)} | {sum(r['n_positive'] == 0 for r in v)} | "
                 f"{sum(r['stable'] for r in v)} | {', '.join(f'{k} {n}' for k, n in cats.items()) or '-'} | {', '.join(f'{k} {n}' for k, n in errs.items()) or '-'} | "
                 f"{(sum(r['router_steps'] for r in v) / len(v)) if v else 0:.0f} |")
    L += ["", "## Coverage per split and category (observed category of the windows)", "",
          "| Split | Category | Target | Families sourced / designed | Variants built here | Problem-containing trajectories | Trajectories with negative windows | "
          "Windows positive (prolonged / immediate) | Windows negative | Slow recoveries | Windows with history >= 8 / >= 16 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    coverage: dict = defaultdict(dict)
    for split in dict.fromkeys(r["split"] for r in rows):
        for c in l5.CATEGORIES:
            built = [r for r in valid if r["split"] == split and r["category"] == c]
            fams = {(r["family_id"], r["origin"]) for r in built}
            ws = [w for w in windows if w["split"] == split and w["category"] == c]
            pos = [w for w in ws if w["label"] == 1]
            cell = {"families_sourced": sum(o == "sourced" for _, o in fams), "families_designed": sum(o == "designed" for _, o in fams),
                    "variants": len(built), "problem_trajectories": len({w["id"] for w in pos}),
                    "negative_trajectories": len({w["id"] for w in ws if w["label"] == 0}), "positive_windows": len(pos),
                    "prolonged": sum(w["reason_class"] == "prolonged_no_progress" for w in pos), "immediate": sum(w["reason_class"] == "immediate_error" for w in pos),
                    "negative_windows": sum(w["label"] == 0 for w in ws), "slow_recoveries": sum(w["slow_recovery"] for w in ws),
                    "history_8": sum(w["history_available"] >= 8 for w in ws), "history_16": sum(w["history_available"] >= 16 for w in ws), "windows": len(ws)}
            coverage[split][c] = cell
            L.append(f"| {split} | {c} | {TARGET[split]} | {cell['families_sourced']} / {cell['families_designed']} | {cell['variants']} | {cell['problem_trajectories']} | "
                     f"{cell['negative_trajectories']} | {cell['positive_windows']} ({cell['prolonged']} / {cell['immediate']}) | {cell['negative_windows']} | "
                     f"{cell['slow_recoveries']} | {cell['history_8']} / {cell['history_16']} of {cell['windows']} |")
    L += ["", "## Variants of the development splits", "",
          "| Variant | Episodes | Yaw | Parameters | Hand-over step | Condition reached | Stop | Router steps | Stable | Windows + / - / masked | Problems | Errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["split"] not in DEVELOPMENT:
            continue
        c = r["reached"]
        cond = "-" if not c else (f"{c['fingers']}, gripper {c['gripper_height_cm']} cm, cube offset {c['cube_offset_xy_cm']} cm, "
                                  f"cube to target {c.get('cube_to_target_xy_cm')} cm, yaw {c['yaw_rel_sym_deg']}")
        L.append(f"| {r['id']} | {'-'.join(map(str, r['episodes']))} | {r['yaw']} | {json.dumps(r['params'])} | {r['handover_step']} | {cond} | {r['stop']} | "
                 f"{r['router_steps']} | {r['stable']} | {r['n_positive']} / {r['n_negative']} / {r['n_masked']} | {', '.join(r['problem_categories']) or '-'} | "
                 f"{', '.join(r['error_types']) or '-'} |")
    slow = [w for w in windows if w["slow_recovery"] and w["split"] in DEVELOPMENT]
    L += ["", "## Slow recoveries of the development splits", "", "| Variant | Step | Category | Progress resumes after |", "|---|---|---|---|"]
    L += [f"| {w['id']} | {w['step']} | {w['category']} | {w['steps_to_progress']} steps |" for w in slow]
    (out_dir / (("summary" if out_dir.name != "coverage" else out_name) + ".md")).write_text("\n".join(L) + "\n")
    (out_dir / (("summary" if out_dir.name != "coverage" else out_name) + ".json")).write_text(json.dumps(
        {"manifests": args.manifests, "label_params": p.record(), "coverage": coverage, "variants": [r for r in rows if r["split"] in DEVELOPMENT],
         "counts": {"variants": len(rows), "valid": len(valid), "router_steps": sum(r["router_steps"] for r in rows)}}, indent=1))
    print("\n".join(L[: L.index("## Variants of the development splits")]))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
