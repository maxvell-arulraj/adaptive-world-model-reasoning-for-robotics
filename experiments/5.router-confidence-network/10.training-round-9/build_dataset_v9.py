#!/usr/bin/env python3
"""Build a round 9 dataset: ``7.training-round-6/build_dataset_v6.py`` run unchanged on the round 9 sources.

The rows, the label columns, the mechanism roles, the usable rows (problematic and acceptable windows of the chosen
mechanisms) and the full step sequences are those of round 6. Round 9 changes the inputs only:

* the trajectories of rounds 3 to 9 (``sources_v9``);
* the scene split ``split_v9`` (``splits/split_v9.json``: problem windows 60 / 20 / 20, ``resplit_v9.py``);
* runs left out by their round 9 run label (``labels/run_labels_development.csv`` and ``run_labels_test.csv``): the
  stuck runs (held-out set 3: two-cube runs with a never-fixed chain of 3 or more tries) and the runs whose setup did
  not reach a valid hand-over (``invalid_setup``). They are counted in ``build_dataset_<name>_excluded.json``.

``--set`` chooses the trajectories (the stored ``split`` column of the held-out files reads ``test``; the file name
says which set it is):

* ``dev`` (default): train and validation of ``split_v9``, stuck and invalid runs left out (``--splits train val``);
* ``test``: the test split of ``split_v9`` (held-out set 2), stuck and invalid runs left out (``--splits test``);
* ``stuck``: the 7 stuck runs (held-out set 3), whatever their split (``--splits test``);
* ``synth``: the synthetic two-cube runs of ``9.training-round-8/runs/heldout_synth2`` (held-out set 1; invalid runs
  of the round 8 labels left out; ``--splits test``).

The output (``dataset_<name>.npz``, its summary and log) goes to this folder.

    .venv/bin/python 10.training-round-9/build_dataset_v9.py --name v9_grasp --mechanisms grasp_retry --splits train val
    .venv/bin/python 10.training-round-9/build_dataset_v9.py --set test --name v9_grasp_test --mechanisms grasp_retry --splits test
"""
from __future__ import annotations

import csv
import json
import sys
import types
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import build_dataset_v6 as bd6  # noqa: E402
import sources_v9 as sv  # noqa: E402

SPLIT_FILE = HERE / "splits" / "split_v9.json"
SYNTH_LABELS = HERE.parent / "9.training-round-8" / "labels" / "run_labels_heldout_synth.csv"
SYNTH_MANIFEST = "r8_heldout_synth2"


def stuck(r: dict) -> bool:
    return r["scene_kind"] != "single" and int(r["unrecovered_chains"] or 0) > 0 and int(r["longest_chain"] or 0) >= 3


def labelled(paths: list[Path]) -> dict:
    """Run id -> 'invalid_setup' / 'stuck' / 'ok'."""
    out = {}
    for path in paths:
        for r in csv.DictReader(path.open()):
            out[r["id"]] = "invalid_setup" if r["run_label"] == "invalid_setup" else "stuck" if stuck(r) else "ok"
    return out


def main() -> None:
    which = "dev"
    if "--set" in sys.argv:
        k = sys.argv.index("--set")
        which = sys.argv[k + 1]
        del sys.argv[k:k + 2]
    if which not in ("dev", "test", "stuck", "synth"):
        sys.exit(f"unknown --set {which}")
    if "--split-map" not in sys.argv:
        sys.argv += ["--split-map", "split_v9"]
    name = sys.argv[sys.argv.index("--name") + 1]
    lab = labelled([SYNTH_LABELS] if which == "synth" else [HERE / "labels" / "run_labels_development.csv", HERE / "labels" / "run_labels_test.csv"])
    seen = Counter()

    def load_split_map(n: str | None) -> dict | None:
        if n != "split_v9":
            return sv.load_split_map(n)
        return {int(k): v for k, v in json.loads(SPLIT_FILE.read_text())["episode_split"].items()}

    def describe(run: dict, src, split_map: dict | None = None) -> dict:
        d = sv.describe(run, src, split_map)
        status = lab.get(d["id"], "unlabelled")
        if which in ("dev", "test"):
            keep = status in ("ok", "unlabelled")      # as in the first dev build: only stuck and invalid runs leave
        elif which == "stuck":
            keep = status == "stuck"
            d["split"] = "test" if keep else "not_in_set"
        else:
            keep = src.manifest == SYNTH_MANIFEST and status == "ok"
            d["split"] = "test" if keep else "not_in_set"
        if not keep and which in ("dev", "test") and status != "unlabelled":
            seen[(status, d["split"])] += 1
            d["split"] = f"excluded_{status}"          # never in --splits: the builder passes over the run
        elif keep and which in ("stuck", "synth"):
            seen[("kept", which)] += 1
        return d

    def sources(splits, r6_manifests=None):
        return sv.sources(["heldout_synth"]) if which == "synth" else sv.sources(splits)

    shim = types.SimpleNamespace(sources=sources, load=sv.load, describe=describe, load_split_map=load_split_map)
    bd6.sv, bd6.HERE = shim, HERE          # round 9 trajectories, split and exclusions in, round 9 folder out
    bd6.main()
    (HERE / f"build_dataset_{name}_excluded.json").write_text(json.dumps(
        {"set": which, "rule": "round 9 run label invalid_setup or stuck left out of dev and test; stuck = two-cube, never-fixed chain of 3 or "
                               "more tries; synth = round 8 heldout_synth2 runs with a valid setup",
         "counts": {f"{w} / {s}": n for (w, s), n in sorted(seen.items(), key=str)}}, indent=1))
    print(f"set {which}: {dict(seen)}")


if __name__ == "__main__":
    main()
