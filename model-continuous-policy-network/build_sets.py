#!/usr/bin/env python3
"""Merge the generated rollouts and the relabelled round 9 runs into the five sets, and write the summary.

``sets/<set>.npz``: one row per visited state.

* ``raw`` (N, 15) the raw observation (``raw_fields``), ``other_cube`` (N, 3) the cube not handled (two-cube scenes);
* ``expert`` (N, 5) the label, ``executed`` (N, 5) the action really applied, ``source`` the source of that action;
* ``origin`` per row: 0 clean expert rollout, 1 noisy expert rollout, 2 expert after a round 9 setup, 3 round 9 run;
* ``after_handover``: the step belongs to the part of the rollout the actor (expert or router) drives;
* ``run`` (index in ``sets/<set>_runs.json``) and ``step``, to rebuild histories.

A rollout of the failure set whose setup never handed over is left out. ``sets/summary.md`` holds the counts.

    <test 9 venv>/bin/python model-continuous-policy-network/build_sets.py --manifest v1
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

import common as c

ORIGINS = {"clean": 0, "noisy": 1, "setup": 2, "round9": 3}
SETS = ["train", "val", "test", "heldout_two_cube", "heldout_failures"]
ROW_KEYS = ("raw", "other_cube", "expert", "executed", "source", "cube", "step")


def load(folder, name):
    if not (folder / f"{name}.npz").exists():
        return None, []
    return dict(np.load(folder / f"{name}.npz")), json.loads((folder / f"{name}_runs.json").read_text())["runs"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="v1")
    args = parser.parse_args()
    out_dir = c.HERE / "sets"
    out_dir.mkdir(exist_ok=True)
    lines = ["# Policy data sets (manifest " + args.manifest + ")", "",
             "| Set | Scenes | Rollouts | Rows | Clean expert | Noisy expert | Expert after a setup | Round 9 runs (relabelled) | Expert stable success |",
             "|---|---|---|---|---|---|---|---|---|"]
    details = []
    for name in SETS:
        parts, runs = {k: [] for k in ROW_KEYS + ("run", "origin", "after_handover")}, []
        for folder in (c.HERE / "generated" / args.manifest, c.HERE / "round9"):
            data, rs = load(folder, name)
            if data is None:
                continue
            for i, r in enumerate(rs):
                if r["handover_step"] is None:                 # the setup never handed over: no actor step
                    continue
                m = data["run"] == i
                for k in ROW_KEYS:
                    parts[k].append(data[k][m])
                n = int(m.sum())
                parts["run"].append(np.full(n, len(runs), dtype=np.int32))
                parts["origin"].append(np.full(n, ORIGINS[r["origin"]], dtype=np.int8))
                parts["after_handover"].append(data["step"][m] >= r["handover_step"])
                runs.append(r)
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        np.savez_compressed(out_dir / f"{name}.npz", **arrays, raw_fields=np.array(c.RAW_FIELDS), action_fields=np.array(c.ACTION_FIELDS))
        (out_dir / f"{name}_runs.json").write_text(json.dumps({"set": name, "sources": c.SOURCES, "origins": ORIGINS, "runs": runs}, indent=1))

        by = lambda o: [r for r in runs if r["origin"] == o]   # noqa: E731
        rows = lambda o: int((arrays["origin"] == ORIGINS[o]).sum())   # noqa: E731
        cell = lambda o: f"{len(by(o))} / {rows(o)}" if by(o) else "-"   # noqa: E731
        expert = [r for r in runs if r["origin"] != "round9"]
        lines.append(f"| {name} | {len({tuple(r['episodes']) for r in runs})} | {len(runs)} | {len(arrays['run'])} | {cell('clean')} | {cell('noisy')} | "
                     f"{cell('setup')} | {cell('round9')} | {sum(r['stable_success'] for r in expert)} of {len(expert)} |")
        if by("setup"):
            fam = Counter(r["family"] for r in by("setup"))
            details.append(f"* `{name}`, expert after a setup, rollouts per setup: " + ", ".join(f"`{k}` {v}" for k, v in sorted(fam.items()))
                           + f"; rows after the hand-over: {int((arrays['after_handover'] & (arrays['origin'] == 2)).sum())}")
        if by("round9"):
            fam = Counter(r["family"] for r in by("round9"))
            m = arrays["origin"] == 3
            details.append(f"* `{name}`, round 9 runs per setup: " + ", ".join(f"`{k}` {v}" for k, v in sorted(fam.items()))
                           + f"; rows after the hand-over: {int((arrays['after_handover'] & m).sum())} of {int(m.sum())}")
        not_done = Counter(r["stop"] for r in expert if r["stop"] != "done")
        if not_done:
            details.append(f"* `{name}`, expert rollouts that did not end with `done`: {dict(not_done)}")
    text = "\n".join(lines + ["", "Cells of the origin columns: rollouts / rows.", ""] + details) + "\n"
    (out_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
