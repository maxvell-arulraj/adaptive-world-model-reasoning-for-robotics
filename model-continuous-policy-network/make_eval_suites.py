#!/usr/bin/env python3
"""Write the closed-loop evaluation suites of the policy study (``manifest/eval_suites_v1.json``).

A suite is a list of rollouts to run with a trained policy in the actor seat of ``common.run_episode`` (stop monitor on,
no noise). Every suite uses the scenes of one split of ``manifest_v1``:

* ``val_clean`` / ``test_clean``: every validation / test scene, from its stored first state;
* ``val_setups`` / ``test_setups``: every validation / test scene once more, with one of the four round 9 setups at
  the severe level (setups cycled over the scenes, own seed per rollout), so the policy takes over from a hard state;
* ``val_noisy`` / ``test_noisy``: every validation / test scene from its first state, with the noise of the noisy
  training rollouts (``manifest_v1`` ``noise``) applied to the policy's own commands: recovery from its own drift;
* ``heldout_two_cube``: the 121 pairs of held-out set 1, from their first state;
* ``heldout_failures``: the 400 setup rollouts of held-out set 2, exactly as in the manifest (same stages and seeds);
* ``train_clean`` / ``train_setups``: the same on the training scenes, for the DAgger rollouts only (never a score).

Selection uses the validation suites only (score: mean success of ``val_setups`` and ``val_noisy``; ``val_clean`` is
near 1 for every policy and is kept as a check). The test and held-out suites are run once, on the finalists.

    <test 9 venv>/bin/python make_eval_suites.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common as c

sys.path.insert(0, str(c.NET / "9.training-round-8"))
import families_v8 as fam  # noqa: E402

SETUPS = ["twist_nudge_at_close", "edge_twist_grasp", "twist_edge_strong", "pad_edge_grasp"]     # as in make_manifest.py of this folder
SEVERE = 3          # (imported by value: another make_manifest.py of the router rounds is on the import path)


def main() -> None:
    m = json.loads((c.HERE / "manifest" / "manifest_v1.json").read_text())
    rng = np.random.default_rng(7)
    split = {int(e): s for e, s in m["scene_split"].items()}
    suites: dict[str, list] = {}
    for s in ("val", "test", "train"):
        scenes = sorted(e for e, v in split.items() if v == s)
        suites[f"{s}_clean"] = [{"id": f"{s}_clean-{e}", "kind": "single", "episodes": [e]} for e in scenes]
        setups = []
        for i, e in enumerate(rng.permutation(scenes)):
            f, seed = SETUPS[i % len(SETUPS)], int(rng.integers(0, 2**31 - 1))
            stages, params = fam.build(f, SEVERE, seed)
            setups.append({"id": f"{s}_setups-{f}-{int(e)}", "kind": "single", "episodes": [int(e)], "family": f, "seed": seed,
                           "yaw": fam.ALL[f][2] or "none", "params": params, "stages": stages})
        suites[f"{s}_setups"] = sorted(setups, key=lambda r: r["episodes"][0])
        suites[f"{s}_noisy"] = [{"id": f"{s}_noisy-{e}", "kind": "single", "episodes": [e], "seed": int(rng.integers(0, 2**31 - 1)),
                                 "noise": m["noise"]} for e in scenes]
    suites["heldout_two_cube"] = [{"id": f"heldout_two_cube-{r['episodes'][0]}-{r['episodes'][1]}", "kind": "two", "episodes": r["episodes"]}
                                  for r in m["rollouts"] if r["set"] == "heldout_two_cube" and r["origin"] == "clean"]
    suites["heldout_failures"] = [{k: r[k] for k in ("id", "kind", "episodes", "family", "seed", "yaw", "params", "stages")}
                                  for r in m["rollouts"] if r["set"] == "heldout_failures"]
    out = c.HERE / "manifest" / "eval_suites_v1.json"
    out.write_text(json.dumps({"name": "eval_suites_v1", "manifest": "v1", "severe_level": fam.LEVELS[SEVERE], "suites": suites}, indent=1))
    for k, v in suites.items():
        print(f"{k:<18} {len(v)} rollouts")


if __name__ == "__main__":
    main()
