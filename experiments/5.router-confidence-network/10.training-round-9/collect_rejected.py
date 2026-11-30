#!/usr/bin/env python3
"""Every setup of a manifest that did not reach the hand-over in any dry-run pass -> ``manifest/rejected_<name>_all.json``.

``generate_v9.py --dry-run`` rewrites ``rejected_<name>.json`` for the variants of its own pass only; this file keeps
the union over all passes, so that a rebuilt manifest never draws a rejected (family, scene) again. For the synthetic
layouts the layout type is kept with the base pair. Reads dry-run files only (rule policy, no router outcome).

    .venv/bin/python 10.training-round-9/collect_rejected.py --manifest night1
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    out = HERE / "manifest" / f"rejected_{args.manifest}_all.json"
    rej = {r["variant"]: r for r in (json.loads(out.read_text()) if out.exists() else [])}
    for p in sorted((HERE / "runs_dry" / args.manifest).glob("*/*/*.json")):
        run = json.loads(p.read_text())
        if not run["summary"]["setup_valid"]:
            s = run["spec"]
            rej[run["id"]] = {"split": s["split"], "family": s["family"], "episodes": s["episodes"], "variant": run["id"],
                              "stop": run["summary"]["stop_reason"], "layout_type": (s.get("layout") or {}).get("type")}
    out.write_text(json.dumps(list(rej.values()), indent=1))
    print(f"{out.name}: {len(rej)} rejected setups {dict(Counter(r['family'] for r in rej.values()))}")


if __name__ == "__main__":
    main()
