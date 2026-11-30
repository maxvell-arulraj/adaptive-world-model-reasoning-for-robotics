#!/usr/bin/env python3
"""Write the manifest of the policy data v1: the scene split and every rollout to generate.

Scenes are episodes of ``cube_single_expert.h5`` (the stored first state: arm, cube, target). Pools:

* episodes 0 to 97: the scenes of the router rounds, kept in their split of ``split_v9`` (round 9), so that the round 9
  runs relabelled by ``relabel_round9.py`` fall in the same split as the new rollouts on the same scene;
* episodes 98 to 130: left out (held-out and final pools of the router rounds);
* ``--new`` episodes from 200 on: new scenes, drawn 80 / 10 / 10 into train / validation / test;
* the next ``2 x --two-cube`` episodes: pairs for the two-cube held-out set (pairs whose cubes or target start closer
  than 8 cm are dropped);
* the next ``--failure`` episodes: scenes of the failure held-out set, each with two of the four round 9 setups at
  the severe level.

Rollouts: one clean expert rollout per scene; noisy rollouts (noise on the executed action, clean label) twice per
training scene and once per scene elsewhere, except in the failure set, where the setup is the disturbance.

    <test 9 venv>/bin/python model-continuous-policy-network/make_manifest.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter

import numpy as np

import common as c

sys.path.insert(0, str(c.NET / "9.training-round-8"))
import families_v8 as fam  # noqa: E402

SETUPS = ["twist_nudge_at_close", "edge_twist_grasp", "twist_edge_strong", "pad_edge_grasp"]     # the round 9 night batches
SEVERE = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="v1")
    parser.add_argument("--first-new", type=int, default=200)
    parser.add_argument("--new", type=int, default=2000)
    parser.add_argument("--two-cube", type=int, default=150, help="pairs drawn for the two-cube held-out set")
    parser.add_argument("--failure", type=int, default=200, help="scenes of the failure held-out set")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    split_v9 = json.loads((c.ROUND9 / "splits" / "split_v9.json").read_text())["episode_split"]
    scene_split = {int(e): s for e, s in split_v9.items() if int(e) <= 97 and s in ("train", "val", "test")}
    new = list(range(args.first_new, args.first_new + args.new))
    order = rng.permutation(len(new))
    n_val = n_test = args.new // 10
    for i, j in enumerate(order):
        scene_split[new[j]] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    two_first = args.first_new + args.new
    pairs = [[two_first + 2 * i, two_first + 2 * i + 1] for i in range(args.two_cube)]
    kept_pairs = [p for p in pairs if c.start_distance_ok(p)]
    fail_first = two_first + 2 * args.two_cube
    fail_scenes = list(range(fail_first, fail_first + args.failure))

    rollouts = []

    def add(split, kind, episodes, origin, rep=0, **extra):
        rid = f"{split}-{origin}-{'-'.join(str(e) for e in episodes)}-r{rep}"
        rollouts.append({"id": rid, "set": split, "kind": kind, "episodes": list(episodes), "origin": origin,
                         "seed": int(rng.integers(0, 2**31 - 1)), **extra})

    for ep, split in sorted(scene_split.items()):
        add(split, "single", [ep], "clean")
        for rep in range(2 if split == "train" else 1):
            add(split, "single", [ep], "noisy", rep)
    for p in kept_pairs:
        add("heldout_two_cube", "two", p, "clean")
        add("heldout_two_cube", "two", p, "noisy")
    for i, ep in enumerate(fail_scenes):
        for j in range(2):
            f = SETUPS[(i + j * (1 + i // len(SETUPS) % 3)) % len(SETUPS)] if j == 0 else SETUPS[(i + 1 + (i // len(SETUPS)) % 3) % len(SETUPS)]
            seed = int(rng.integers(0, 2**31 - 1))
            stages, params = fam.build(f, SEVERE, seed)
            rollouts.append({"id": f"heldout_failures-{f}-{ep}-L{SEVERE}", "set": "heldout_failures", "kind": "single", "episodes": [ep],
                             "origin": "setup", "seed": seed, "family": f, "level": fam.LEVELS[SEVERE], "yaw": fam.ALL[f][2] or "none",
                             "params": params, "stages": stages})
    assert len({r["id"] for r in rollouts}) == len(rollouts)

    sets = ["train", "val", "test", "heldout_two_cube", "heldout_failures"]
    manifest = {"name": args.name, "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "args": vars(args),
                "dataset": str(c.DATASET.relative_to(c.ROOT)), "scene_split": {str(e): s for e, s in sorted(scene_split.items())},
                "pools": {"router_round_scenes": "0-97 (split_v9)", "left_out": "98-130", "new": [new[0], new[-1]],
                          "two_cube_pairs": {"drawn": len(pairs), "kept": len(kept_pairs), "episodes": [pairs[0][0], pairs[-1][1]]},
                          "failure_scenes": [fail_scenes[0], fail_scenes[-1]]},
                "noise": {"sigma": 0.2, "burst_p": 0.03, "burst_steps": [2, 6], "flip_p": 0.2},
                "setups": SETUPS, "rollouts": rollouts}
    (c.HERE / "manifest").mkdir(exist_ok=True)
    path = c.HERE / "manifest" / f"manifest_{args.name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path.relative_to(c.ROOT)}: {len(rollouts)} rollouts")
    for s in sets:
        rs = [r for r in rollouts if r["set"] == s]
        print(f"  {s:<17} scenes {len({tuple(r['episodes']) for r in rs}):>5}, rollouts {len(rs):>5}, "
              f"{dict(Counter(r.get('family', r['origin']) for r in rs))}")


if __name__ == "__main__":
    main()
