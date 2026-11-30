#!/usr/bin/env python3
"""Build a round 9 manifest whose every variant reaches the hand-over in a dry run (rule policy, no router).

Loop (at most ``--passes`` times): write the manifest (``make_manifest_v9.py``, the rejected setups of earlier passes
banned), dry-run it (``generate_v9.py --dry-run`` in the router-test venv), gather the rejected setups
(``collect_rejected.py``), then check every variant of the manifest: its dry-run file must exist, carry the manifest's
seed and reach the hand-over. A dry-run file left by an earlier pass under the same id with another seed (a redraw
keeps some ids and changes their seeds) is moved to the trash with ``trash-put`` and run again. The loop ends when
every variant is good.

    .venv/bin/python 10.training-round-9/prepare_manifest.py --name night1 --splits train val test \
        --families twist_nudge_at_close ... --allocation 9.training-round-8/manifest/allocation_night1.json --batch 6
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP / ".venv" / "bin" / "python")
T9 = str(EXP.parent / "2.system-1-model-router-openjev" / "tests" / "9.test_closed_loop" / ".venv" / "bin" / "python")
ENV = {**os.environ, "MUJOCO_GL": "egl", "HF_HOME": str(Path.home() / ".cache" / "huggingface"),
       "HUGGINGFACE_HUB_CACHE": str(Path.home() / ".cache" / "huggingface" / "hub")}


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=EXP, env=ENV)


def check(name: str) -> tuple[list[str], list[str]]:
    """(variants not good, stale dry-run folders) of the current manifest."""
    m = json.loads((HERE / "manifest" / f"manifest_{name}.json").read_text())
    bad, stale = [], []
    for v in m["rollouts"]:
        d = HERE / "runs_dry" / name / v["split"] / v["id"]
        p = d / f"{v['id']}.json"
        if not p.exists() or (d / ".partial").exists():
            bad.append(v["id"])
            continue
        r = json.loads(p.read_text())
        if r["spec"]["seed"] != v["seed"]:
            stale.append(str(d))
            bad.append(v["id"])
        elif not r["summary"]["setup_valid"]:
            bad.append(v["id"])
    return bad, stale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--passes", type=int, default=5)
    args, rest = parser.parse_known_args()        # every other option goes to make_manifest_v9.py unchanged
    rejected = HERE / "manifest" / f"rejected_{args.name}_all.json"
    for k in range(args.passes):
        extra = ["--rejected", rejected.name] if rejected.exists() else []
        run([PY, str(HERE / "make_manifest_v9.py"), "--name", args.name, *rest, *extra])
        bad, stale = check(args.name)
        for d in stale:
            run(["trash-put", d])
        run([T9, str(HERE / "generate_v9.py"), "--manifest", args.name, "--dry-run"])
        run([PY, str(HERE / "collect_rejected.py"), "--manifest", args.name])
        bad, stale = check(args.name)
        print(f"pass {k + 1}: {len(bad)} variants not good ({len(stale)} stale)", flush=True)
        if not bad:
            print(f"manifest_{args.name}.json ready: every variant reaches the hand-over in the dry run")
            return
        if stale:                                  # stale files are trashed and run again in the next pass
            continue
    sys.exit(f"manifest_{args.name}.json not ready after {args.passes} passes")


if __name__ == "__main__":
    main()
