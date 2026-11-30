#!/usr/bin/env python3
"""Write a deterministic variant manifest of round 5 before any generation.

For every split and every mechanism family (``families.py``) the manifest fixes the **template families** first, then
their variants:

1. A template family is a mechanism bound to the episodes of one template. For a sourced mechanism the templates are the
   mined events of that split in ``templates/source_templates.json`` (distinct episodes, seeded order); when a split has
   fewer mined events than asked, the remaining families are drawn from the split's episode pool and marked
   ``designed``. Designed mechanisms always draw from the pool. A two-cube family takes both episodes from one pool.
2. Each family receives one variant per requested severity level and replicate, each with its own seed. All variants
   of a family carry the family's split.

The pools are those of the round 3 manifest (rounds 1 and 3, unchanged). The same arguments give the same manifest;
batches are separate manifests with different names and ``--batch`` numbers (the batch number enters the seed and
``--skip-families`` keeps a later batch on new episodes where the pool allows).

    .venv/bin/python 6.training-round-5/make_variant_manifest.py --name pilot --splits train --families-per-mechanism 1 --levels 2 3
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import families as fam  # noqa: E402

R3_MANIFEST = HERE.parent / "4.training-round-3" / "manifest" / "manifest_v3.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test", "final"])
    parser.add_argument("--mechanisms", nargs="+", default=list(fam.FAMILIES), help="mechanism families to include")
    parser.add_argument("--families-per-mechanism", type=int, nargs="+", default=[1],
                        help="template families per mechanism: one number for all splits or one per split, in the order of --splits")
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3], help="severity levels of each family (0 nominal to 3 severe)")
    parser.add_argument("--replicates", type=int, default=1, help="variants per level (each with its own seed and free parameters)")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--exclude-manifests", nargs="*", default=[], help="earlier variant manifests whose family episodes are avoided first")
    parser.add_argument("--rejected", nargs="*", default=[], help="rejected_<name>.json files of dry runs: episodes on which a mechanism's "
                        "setup did not reach the hand-over are never drawn again for that mechanism")
    parser.add_argument("--out-dir", type=Path, default=HERE / "manifest")
    args = parser.parse_args()

    pools = json.loads(R3_MANIFEST.read_text())["pools"]
    templates = json.loads((HERE / "templates" / "source_templates.json").read_text())["templates"]
    per_split = args.families_per_mechanism * len(args.splits) if len(args.families_per_mechanism) == 1 else args.families_per_mechanism
    if len(per_split) != len(args.splits):
        parser.error("--families-per-mechanism needs one value or one per split")
    used_before: dict = {}
    for name in args.exclude_manifests:
        for f in json.loads((args.out_dir / f"manifest_{name}.json").read_text())["families"]:
            used_before.setdefault((f["split"], f["mechanism"]), set()).add(tuple(f["episodes"]))

    banned: dict = {}
    for name in args.rejected:
        for r in json.loads((args.out_dir / name).read_text()):
            banned.setdefault((r["split"], r["mechanism"]), set()).add(tuple(r["episodes"]))

    families, variants = [], []
    for split, n_fam in zip(args.splits, per_split):
        pool = pools[split]
        for mech in args.mechanisms:
            builder, category, origin, kind, yaw_fixed, selector = fam.FAMILIES[mech]
            rng = np.random.default_rng([args.seed, args.batch, sorted(fam.FAMILIES).index(mech), ["train", "val", "test", "final"].index(split)])
            avoid = used_before.get((split, mech), set())
            ban = banned.get((split, mech), set())
            chosen: list[tuple[tuple, str | None, str]] = []          # (episodes, template id, origin)
            if selector is not None:
                cand = [t for t in templates if t["split"] == split and t["type"] == selector[0] and t["mechanism"] in selector[1] and t["kind"] == kind]
                order = rng.permutation(len(cand))
                for prefer_new in (True, False):
                    for i in order:
                        ep = tuple(cand[i]["episodes"])
                        if len(chosen) < n_fam and ep not in ban and ep not in [c[0] for c in chosen] and (ep not in avoid or not prefer_new):
                            chosen.append((ep, cand[i]["template_id"], "sourced"))
            for prefer_new in (True, False):                          # designed families, and the fill-up of a sourced mechanism
                for _ in range(200):
                    if len(chosen) >= n_fam:
                        break
                    ep = tuple(int(e) for e in rng.choice(pool, size=1 if kind == "single" else 2, replace=False))
                    if ep not in ban and ep not in [c[0] for c in chosen] and (ep not in avoid or not prefer_new):
                        chosen.append((ep, None, "designed"))
            for k, (ep, template_id, fam_origin) in enumerate(chosen):
                fid = f"{split}-b{args.batch}-{mech}-{k}"
                families.append({"family_id": fid, "split": split, "mechanism": mech, "category": category, "origin": fam_origin,
                                 "mechanism_origin": origin, "kind": kind, "episodes": list(ep), "source_template": template_id})
                for level in args.levels:
                    for rep in range(args.replicates):
                        seed = int(rng.integers(0, 2**31 - 1))
                        stages, params = builder(level, np.random.default_rng(seed))
                        yaw = yaw_fixed or ("geometric" if rng.random() < 0.7 else "none")
                        variants.append({"id": f"{fid}-L{level}" + (f"r{rep}" if args.replicates > 1 else ""), "split": split, "family_id": fid,
                                         "family": mech, "category": category, "origin": fam_origin, "source_template": template_id,
                                         "level": fam.LEVELS[level], "kind": kind, "episodes": list(ep), "yaw": yaw, "seed": seed,
                                         "params": params, "stages": stages})
    for v in variants:                                                # the split isolation rule, checked on the manifest itself
        assert all(e in pools[v["split"]] for e in v["episodes"]), v["id"]
    assert len({v["id"] for v in variants}) == len(variants)

    manifest = {"name": args.name, "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "batch": args.batch, "seed": args.seed,
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "pools": pools,
                "levels": fam.LEVELS, "families": families, "rollouts": variants}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"manifest_{args.name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path}: {len(families)} template families, {len(variants)} variants")
    for split in args.splits:
        fs = [f for f in families if f["split"] == split]
        vs = [v for v in variants if v["split"] == split]
        print(f"  {split:<6} families {len(fs)} (sourced {sum(f['origin'] == 'sourced' for f in fs)}, designed {sum(f['origin'] == 'designed' for f in fs)}), "
              f"variants {len(vs)}, per category {dict(Counter(v['category'] for v in vs))}")


if __name__ == "__main__":
    main()
