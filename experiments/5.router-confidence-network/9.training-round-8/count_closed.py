#!/usr/bin/env python3
"""Counts of a closed set (test or held-out): variants planned and run, setups valid, per family and per layout type.

Nothing about the router's behaviour is read: only whether a run file exists and whether its setup reached the
hand-over (decided by the rule policy before the router acts). Output: ``closed/counts_<manifest>.md``.

    .venv/bin/python 9.training-round-8/count_closed.py --manifest heldout_synth
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    m = json.loads((HERE / "manifest" / f"manifest_{args.manifest}.json").read_text())
    st = defaultdict(lambda: [0, 0, 0])
    for v in m["rollouts"]:
        key = (v["split"], v["family"], (v.get("layout") or {}).get("type", "-"))
        st[key][0] += 1
        p = HERE / "runs" / args.manifest / v["split"] / v["id"] / f"{v['id']}.json"
        if p.exists() and not (p.parent / ".partial").exists():
            st[key][1] += 1
            st[key][2] += int(json.loads(p.read_text())["summary"]["setup_valid"])
    L = [f"# Counts of the closed manifest `{args.manifest}`", "", "Counts only: no outcome of the router is read.", "",
         "| Split | Family | Layout | Planned | Run | Setup valid |", "|---|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for (split, f, lay), (a, b, c) in sorted(st.items()):
        L.append(f"| {split} | {f} | {lay} | {a} | {b} | {c} |")
        tot = [tot[0] + a, tot[1] + b, tot[2] + c]
    L += [f"| **all** | | | {tot[0]} | {tot[1]} | {tot[2]} |"]
    (HERE / "closed").mkdir(exist_ok=True)
    (HERE / "closed" / f"counts_{args.manifest}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
