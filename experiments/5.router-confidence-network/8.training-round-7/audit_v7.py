#!/usr/bin/env python3
"""Grasp-retry coverage of round 7: every trajectory (round 3, round 5, round 7) under the round 6 split.

Uses ``collect`` and ``stats`` of the round 6 audit (imported, unchanged). Reported per split: problematic and
acceptable windows, retry chains, runs, source families (one family bound to one scene), the largest family share and
the coverage verdict; per generator (development splits only) the runs, the runs with a problem and the windows; the
test split is counted, never listed. Writes ``audit/audit_<name>.md`` and ``.json``.

    .venv/bin/python 8.training-round-7/audit_v7.py --name after_main
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import audit_mechanisms as am  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v7 as sv  # noqa: E402

M = "grasp_retry"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--manifests", nargs="*", default=None, help="round 7 manifests (default: all generated)")
    args = parser.parse_args()
    split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
    rows, inst = am.collect(sv.sources(["train", "val", "test"], args.manifests), mv.Params(), mv.l5.Params(), split_map)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    res = {"name": args.name, "generated": stamp, "manifests": args.manifests or sv.r7_manifests(), "splits": {}, "per_round": {}, "per_generator": {}}
    L = [f"# Round 7 grasp-retry audit `{args.name}` ({stamp})", "",
         f"All trajectories under `{sv.SPLIT_MAP_NAME}` (runs whose episodes fall apart left out); round 7 manifests: {', '.join(res['manifests']) or 'none'}. "
         "Test counted only.", "",
         "| Split | Problematic windows (prolonged / immediate) | Acceptable windows | Ambiguous | Chains with a problem / acceptable only | Runs problematic / acceptable | "
         "Source families problematic / acceptable | Generators with a problem | Largest family share | Coverage |", "|---|---|---|---|---|---|---|---|---|---|"]
    for split in ("train", "val", "test"):
        s = am.stats(rows, inst, M, split)
        res["splits"][split] = s if split != "test" else {k: v for k, v in s.items() if isinstance(v, (int, float)) or k == "coverage"}   # test: counts only
        L.append(f"| {split} | {s['problematic']} ({s['problematic_prolonged']} / {s['problematic_immediate']}) | {s['acceptable']} | {s['windows'].get('ambiguous', 0)} | "
                 f"{s['instances_with_problem']} / {s['instances_acceptable_only']} | {s['runs_problematic']} / {s['runs_acceptable']} | "
                 f"{s['families_problematic']} / {s['families_acceptable']} | {len(s['generators_problematic'])} | {100 * s['top_family_share']:.0f} % | {s['coverage']} |")
    L += ["", "## Problematic and acceptable windows per round of origin", "", "| Split | Round 3 rollouts | Round 5 variants | Round 7 variants |", "|---|---|---|---|"]
    rnd = lambda r: "round3" if r["manifest"] == "round3" else ("round7" if r["origin"] == "designed_r7" else "round5")  # noqa: E731
    for split in ("train", "val", "test"):
        c = Counter((rnd(r), r["role"]) for r in rows if r["split"] == split and r["mechanism_tag"] == M)
        res["per_round"][split] = {f"{k[0]}:{k[1]}": v for k, v in c.items()}
        L.append(f"| {split} | " + " | ".join(f"{c[(k, 'problematic')]} / {c[(k, 'acceptable')]}" for k in ("round3", "round5", "round7")) + " |")
    L += ["", "Cells: problematic / acceptable windows.", "", "## Per generator (development splits; round 5 and round 7 variants)", "",
          "| Generator | Runs train / val | Runs with a problem train / val | Problematic windows train / val | Acceptable windows train / val |", "|---|---|---|---|---|"]
    for g in sorted({r["generator"] for r in rows if r["manifest"] != "round3"}):
        y = {}
        for split in ("train", "val"):
            rs = [r for r in rows if r["generator"] == g and r["split"] == split]
            y[split] = {"runs": len({r["id"] for r in rs}), "problem_runs": len({r["id"] for r in rs if r["mechanism_tag"] == M and r["role"] == "problematic"}),
                        "problematic": sum(r["mechanism_tag"] == M and r["role"] == "problematic" for r in rs),
                        "acceptable": sum(r["mechanism_tag"] == M and r["role"] == "acceptable" for r in rs)}
        res["per_generator"][g] = y
        if y["train"]["runs"] + y["val"]["runs"]:
            L.append(f"| {g} | {y['train']['runs']} / {y['val']['runs']} | {y['train']['problem_runs']} / {y['val']['problem_runs']} | "
                     f"{y['train']['problematic']} / {y['val']['problematic']} | {y['train']['acceptable']} / {y['val']['acceptable']} |")
    for split in ("train", "val"):
        s = res["splits"][split]
        L += ["", f"* {split}: failure kinds {json.dumps(s['failure_kinds'])}; error types of the problematic windows {json.dumps(s['error_types'])}; "
              f"categories {json.dumps(s['categories_problematic'])}"]
    (HERE / "audit").mkdir(exist_ok=True)
    (HERE / "audit" / f"audit_{args.name}.md").write_text("\n".join(L) + "\n")
    (HERE / "audit" / f"audit_{args.name}.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
