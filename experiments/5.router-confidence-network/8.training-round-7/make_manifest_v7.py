#!/usr/bin/env python3
"""Write a deterministic round 7 manifest of grasp variants on the scenes of the round 6 split.

For every split and family the manifest fixes the number of variants (``--per-family``, or ``--allocation`` from
``select_families.py``), then the scenes and the strengths:

* **Scenes** come from the episodes of the split in ``split_v6`` only (a two-cube scene takes both episodes from it),
  so the scene-level split holds by construction. Scenes not used before by the same family (round 5 manifests,
  earlier round 7 manifests) come first, in a seeded order; scenes on which a setup of that family did not reach the
  hand-over in a dry run (``--rejected``) are never drawn. When a family needs more variants than the split has new
  scenes, the scenes are reused with other strengths and seeds. A template family is one family bound to one scene:
  its variants share ``family_id``.
* **Strengths** cycle through ``--levels`` (default 1 2 3 2 3: one mild, two moderate, two severe in five), with a
  per-family offset; every variant draws its free parameters with its own seed.
* **Order**: the variants of all splits and families are interleaved in proportion, so that a run stopped by its time
  limit leaves every split and family with its share.

    .venv/bin/python 8.training-round-7/make_manifest_v7.py --name trial --splits train --per-family 8
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import families_v7 as fam  # noqa: E402
import sources_v7 as sv  # noqa: E402

R5_MANIFESTS = HERE.parent / "6.training-round-5" / "manifest"
SPLIT_INDEX = {"train": 0, "val": 1, "test": 2}


def used_scenes(exclude_r7: list[str]) -> dict:
    """(family, scene) pairs used before: every round 5 manifest and the named round 7 manifests."""
    used = defaultdict(set)
    paths = sorted(R5_MANIFESTS.glob("manifest_*.json")) + [HERE / "manifest" / f"manifest_{m}.json" for m in exclude_r7]
    for p in paths:
        if p.exists():
            for f in json.loads(p.read_text())["families"]:
                used[f["mechanism"]].add(tuple(f["episodes"]))
    return used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"])
    parser.add_argument("--families", nargs="+", default=list(fam.FAMILIES))
    parser.add_argument("--per-family", type=int, nargs="+", default=[8], help="variants per family: one value or one per split")
    parser.add_argument("--allocation", type=Path, default=None, help="JSON {split: {family: variants}} (select_families.py); overrides --per-family")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 2, 3])
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--exclude-r7", nargs="*", default=[], help="earlier round 7 manifests whose scenes come last for the same family")
    parser.add_argument("--rejected", nargs="*", default=[], help="rejected_<name>.json files of dry runs (family, scene pairs never drawn again)")
    args = parser.parse_args()

    split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
    pools = sv.split_episodes(split_map)
    if args.allocation:
        alloc = json.loads(args.allocation.read_text())["allocation"]
        alloc = {s: {f: int(n) for f, n in alloc[s].items() if f in args.families} for s in args.splits}
    else:
        per = args.per_family * len(args.splits) if len(args.per_family) == 1 else args.per_family
        alloc = {s: {f: n for f in args.families} for s, n in zip(args.splits, per)}
    used = used_scenes(args.exclude_r7)
    banned = defaultdict(set)
    for name in args.rejected:
        for r in json.loads((HERE / "manifest" / name).read_text()):
            banned[r["family"]].add(tuple(r["episodes"]))

    families, variants = {}, []
    for split in args.splits:
        eps = pools[split]
        for fi, f in enumerate(args.families):
            n = alloc[split].get(f, 0)
            if n <= 0:
                continue
            builder, kind, yaw_fixed, what = fam.FAMILIES[f]
            rng = np.random.default_rng([args.seed, args.batch, sorted(fam.FAMILIES).index(f), SPLIT_INDEX[split]])
            if kind == "single":
                cand = [(e,) for e in eps]
            else:
                cand = [(a, b) for a in eps for b in eps if a != b]
            cand = [c for c in cand if c not in banned[f]]
            order = [cand[i] for i in rng.permutation(len(cand))]
            fresh = [c for c in order if c not in used[f]]
            seen = [c for c in order if c in used[f]]
            if kind == "two":                                   # one pair per first episode before any repeat, for scene variety
                firsts, spread = set(), []
                for c in fresh:
                    if c[0] not in firsts:
                        spread.append(c)
                        firsts.add(c[0])
                fresh = spread + [c for c in fresh if c not in spread]
            scenes = fresh + seen
            count = Counter()
            for k in range(n):
                ep = scenes[k % len(scenes)]
                level = args.levels[(k + fi) % len(args.levels)]
                fid = f"{split}-r7b{args.batch}-{f}-{'-'.join(str(e) for e in ep)}"
                families.setdefault(fid, {"family_id": fid, "split": split, "mechanism": f, "kind": kind, "episodes": list(ep), "origin": "designed_r7",
                                          "what": what, "fresh_scene": ep not in used[f]})
                rep = count[(fid, level)]
                count[(fid, level)] += 1
                seed = int(rng.integers(0, 2**31 - 1))
                stages, params = fam.build(f, level, seed)
                yaw = yaw_fixed or ("geometric" if rng.random() < 0.7 else "none")
                variants.append({"id": f"{fid}-L{level}r{rep}", "split": split, "family_id": fid, "family": f, "category": "grasping", "origin": "designed_r7",
                                 "source_template": None, "level": fam.LEVELS[level], "kind": kind, "episodes": list(ep), "yaw": yaw, "seed": seed,
                                 "params": params, "stages": stages, "_order": (k + 0.5) / n})
    variants.sort(key=lambda v: (v["_order"], SPLIT_INDEX[v["split"]], v["family"]))       # proportional interleaving
    for v in variants:
        del v["_order"]
        assert all(split_map[e] == v["split"] for e in v["episodes"]), v["id"]          # the scene-level split, checked on the manifest
    assert len({v["id"] for v in variants}) == len(variants)

    manifest = {"name": args.name, "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "batch": args.batch, "seed": args.seed,
                "split_map": sv.SPLIT_MAP_NAME, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "allocation": alloc, "levels": fam.LEVELS, "families": list(families.values()), "rollouts": variants}
    (HERE / "manifest").mkdir(exist_ok=True)
    path = HERE / "manifest" / f"manifest_{args.name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path.name}: {len(families)} template families (family bound to a scene), {len(variants)} variants")
    for split in args.splits:
        vs = [v for v in variants if v["split"] == split]
        fs = [f for f in families.values() if f["split"] == split]
        print(f"  {split:<5} variants {len(vs)}, scenes {len({tuple(v['episodes']) for v in vs})}, template families {len(fs)} "
              f"(fresh scenes {sum(f['fresh_scene'] for f in fs)}), per family {dict(Counter(v['family'] for v in vs))}, "
              f"per level {dict(sorted(Counter(v['level'] for v in vs).items()))}")


if __name__ == "__main__":
    main()
