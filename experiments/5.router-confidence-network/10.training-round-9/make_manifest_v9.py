#!/usr/bin/env python3
"""Write a deterministic round 9 manifest: development splits of ``split_v6``, or one of the two held-out sets.

``9.training-round-8/make_manifest_v8.py`` with round 9 ids (``r9b<batch>``), the round 8 setups (``families_v8``)
and layout box, and ``--exclude-earlier`` reading earlier manifests of round 9 or round 8.

Splits and their scenes:

* ``train``, ``val``, ``test``: the episodes of that split in ``split_v6`` only (a two-cube scene takes both episodes
  from it), as in round 7;
* ``heldout_final``: the final pool, episodes 101 to 130 (never in ``split_v6``, never trained on): the training kinds
  of setup on new scenes;
* ``heldout_synth``: two-cube scenes built on the excluded episodes 98 to 100 (arm start state), with **synthetic
  layouts**: both cubes and the target are moved before the first step to an arrangement that is rare in the training
  scenes, one drawn per variant, cycling through ``clutter`` (the two cubes 6 to 8.5 cm apart), ``near_stack`` (the
  second cube 6 to 9 cm from the target) and ``corners`` (both cubes near the corners of the workspace); positions stay
  inside the box of the dataset's start positions (``layout/bounds.json``). Only the two-cube setups of round 8 that
  no training run has (``families_v8.HELD_OUT_SYNTH``) and the undisturbed two-cube grasp are allowed there.

Every family states the splits it may enter (``families_v8.ALL``); a ``setup_check`` manifest (training scenes only)
may hold any family, and its runs never enter a dataset. Scenes rejected by a dry run (``--rejected``) are never drawn;
strengths cycle through ``--levels``; a family bound to one scene (or base pair) shares a ``family_id``; splits and
families are interleaved in proportion. The scene rule of every split is asserted on every variant.

    .venv/bin/python 10.training-round-9/make_manifest_v9.py --name night1 --splits train val test --families twist_edge_strong ... --allocation <json>
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUND8 = HERE.parent / "9.training-round-8"
sys.path.insert(0, str(ROUND8))
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
import families_v8 as fam  # noqa: E402
import sources_v7 as sv  # noqa: E402

R5_MANIFESTS = HERE.parent / "6.training-round-5" / "manifest"
R7_MANIFESTS = HERE.parent / "8.training-round-7" / "manifest"
SPLIT_INDEX = {"train": 0, "val": 1, "test": 2, "heldout_final": 3, "heldout_synth": 4}
FINAL_POOL = list(range(101, 131))
EXCLUDED = [98, 99, 100]
LAYOUTS = ("clutter", "near_stack", "corners")
MIN_SEP, FAR = 0.06, 0.12      # m: no two objects closer than MIN_SEP; "far" objects at least FAR apart


def used_scenes(exclude_r8: list[str]) -> dict:
    """Scenes used before, per family name: every round 5 and round 7 manifest and the named round 8 or 9 manifests."""
    used = defaultdict(set)
    paths = (sorted(R5_MANIFESTS.glob("manifest_*.json")) + sorted(R7_MANIFESTS.glob("manifest_*.json"))
             + [(HERE if (HERE / "manifest" / f"manifest_{m}.json").exists() else ROUND8) / "manifest" / f"manifest_{m}.json" for m in exclude_r8])
    for p in paths:
        if p.exists():
            for f in json.loads(p.read_text())["families"]:
                used[f["mechanism"]].add(tuple(f["episodes"]))
    return used


def in_box(p, box, margin=0.02) -> bool:
    return box["x"][0] + margin <= p[0] <= box["x"][1] - margin and box["y"][0] + margin <= p[1] <= box["y"][1] - margin


def far_enough(p, others, d) -> bool:
    return all(math.dist(p, o) >= d for o in others)


def corner_point(rng, box) -> list[float]:
    x = box["x"][0] + 0.02 + rng.uniform(0, 0.05) if rng.random() < 0.5 else box["x"][1] - 0.02 - rng.uniform(0, 0.05)
    y = box["y"][0] + 0.02 + rng.uniform(0, 0.08) if rng.random() < 0.5 else box["y"][1] - 0.02 - rng.uniform(0, 0.08)
    return [float(x), float(y)]


def is_corner(p, box) -> bool:
    return ((p[0] <= box["x"][0] + 0.07 or p[0] >= box["x"][1] - 0.07) and (p[1] <= box["y"][0] + 0.10 or p[1] >= box["y"][1] - 0.10))


def draw_layout(kind: str, rng: np.random.Generator, box: dict) -> dict:
    """Cube 1, cube 2 and target xy (m) of one synthetic arrangement, by rejection inside the box."""
    def uniform():
        return [float(rng.uniform(box["x"][0] + 0.02, box["x"][1] - 0.02)), float(rng.uniform(box["y"][0] + 0.02, box["y"][1] - 0.02))]

    def around(c, lo, hi):
        d, a = rng.uniform(lo, hi), rng.uniform(0, 2 * math.pi)
        return [float(c[0] + d * math.cos(a)), float(c[1] + d * math.sin(a))]
    for _ in range(10000):
        if kind == "clutter":
            c1 = uniform()
            c2 = around(c1, 0.06, 0.085)
            t = uniform()
            ok = in_box(c2, box) and far_enough(t, [c1, c2], FAR)
        elif kind == "near_stack":
            t = uniform()
            c2 = around(t, 0.06, 0.09)
            c1 = uniform()
            ok = in_box(c2, box) and far_enough(c1, [t, c2], FAR)
        else:
            c1, c2 = corner_point(rng, box), corner_point(rng, box)
            t = uniform()
            ok = math.dist(c1, c2) >= FAR and far_enough(t, [c1, c2], FAR)
        if ok and far_enough(c1, [c2, t], MIN_SEP) and far_enough(c2, [t], MIN_SEP):
            return {"type": kind, "cube_1": [round(v, 4) for v in c1], "cube_2": [round(v, 4) for v in c2], "target": [round(v, 4) for v in t]}
    raise RuntimeError(f"no {kind} layout found")


def training_share(bounds: dict, box: dict) -> dict:
    """How often each synthetic arrangement occurs among the two-cube scenes of the episodes 0 to 97 (pairs a, b)."""
    st = {int(k): v for k, v in bounds["starts"].items()}
    n, hits = 0, Counter()
    for a in range(98):
        for b in range(98):
            if a == b:
                continue
            c1, c2, t = st[a]["cube"][:2], st[b]["cube"][:2], st[a]["target"][:2]
            n += 1
            hits["clutter"] += int(0.06 <= math.dist(c1, c2) <= 0.085 and far_enough(t, [c1, c2], FAR))
            hits["near_stack"] += int(0.06 <= math.dist(c2, t) <= 0.09 and far_enough(c1, [t, c2], FAR))
            hits["corners"] += int(is_corner(c1, box) and is_corner(c2, box) and math.dist(c1, c2) >= FAR and far_enough(t, [c1, c2], FAR))
    return {k: round(hits[k] / n, 4) for k in LAYOUTS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--splits", nargs="+", default=["train"], choices=list(SPLIT_INDEX))
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--per-family", type=int, nargs="+", default=[10], help="variants per family: one value or one per split")
    parser.add_argument("--allocation", type=Path, default=None, help="JSON {split: {family: variants}}; overrides --per-family")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 2, 3])
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--purpose", default="dataset", choices=["dataset", "setup_check"])
    parser.add_argument("--exclude-earlier", dest="exclude_r8", nargs="*", default=[], help="earlier round 8 or 9 manifests whose scenes come last for the same family")
    parser.add_argument("--rejected", nargs="*", default=[], help="rejected_<name>_all.json files of dry runs (family, scene pairs never drawn again)")
    args = parser.parse_args()

    unknown = [f for f in args.families if f not in fam.ALL]
    if unknown:
        parser.error(f"unknown families {unknown}")
    for s in args.splits:
        if args.purpose == "setup_check":
            if s != "train":
                parser.error("a setup check runs on training scenes only")
            continue
        refused = [f for f in args.families if s not in fam.ALL[f][3]]
        if refused:
            parser.error(f"{refused} are not allowed in {s} (allowed splits: {[fam.ALL[f][3] for f in refused]})")

    split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
    pools = {**sv.split_episodes(split_map), "heldout_final": FINAL_POOL, "heldout_synth": EXCLUDED}
    bounds = json.loads((ROUND8 / "layout" / "bounds.json").read_text())
    box = bounds["box_xy_m"]
    if args.allocation:
        alloc = json.loads(args.allocation.read_text())["allocation"]
        alloc = {s: {f: int(n) for f, n in alloc[s].items() if f in args.families} for s in args.splits}
    else:
        per = args.per_family * len(args.splits) if len(args.per_family) == 1 else args.per_family
        alloc = {s: {f: n for f in args.families} for s, n in zip(args.splits, per)}
    used = used_scenes(args.exclude_r8)
    banned = defaultdict(set)
    for name in args.rejected:
        for r in json.loads((HERE / "manifest" / name).read_text()):
            banned[r["family"]].add(tuple(r["episodes"]) + ((r["layout_type"],) if r.get("layout_type") else ()))

    families, variants = {}, []
    for split in args.splits:
        eps = pools[split]
        for fi, f in enumerate(args.families):
            n = alloc[split].get(f, 0)
            if n <= 0:
                continue
            builder, kind, yaw_fixed, allowed, parent, what = fam.ALL[f]
            rng = np.random.default_rng([args.seed, args.batch, sorted(fam.ALL).index(f), SPLIT_INDEX[split]])
            cand = [(e,) for e in eps] if kind == "single" else [(a, b) for a in eps for b in eps if a != b]
            if split != "heldout_synth":
                cand = [c for c in cand if c not in banned[f]]
            order = [cand[i] for i in rng.permutation(len(cand))]
            seen_before = used[f] | used[parent]
            fresh = [c for c in order if c not in seen_before]
            seen = [c for c in order if c in seen_before]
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
                fid = f"{split}-r9b{args.batch}-{f}-{'-'.join(str(e) for e in ep)}"
                families.setdefault(fid, {"family_id": fid, "split": split, "mechanism": f, "kind": kind, "episodes": list(ep), "origin": "designed_r9",
                                          "what": what, "fresh_scene": ep not in seen_before})
                rep = count[(fid, level)]
                count[(fid, level)] += 1
                seed = int(rng.integers(0, 2**31 - 1))
                stages, params = fam.build(f, level, seed)
                yaw = yaw_fixed or ("geometric" if rng.random() < 0.7 else "none")
                v = {"id": f"{fid}-L{level}r{rep}", "split": split, "family_id": fid, "family": f, "category": "grasping", "origin": "designed_r9",
                     "purpose": args.purpose, "source_template": None, "level": fam.LEVELS[level], "kind": kind, "episodes": list(ep), "yaw": yaw,
                     "seed": seed, "params": params, "stages": stages, "_order": (k + 0.5) / n}
                if split == "heldout_synth":
                    lk = LAYOUTS[(k + fi) % len(LAYOUTS)]
                    for _ in range(50):                       # a layout type rejected on this base pair is skipped for this family
                        if tuple(ep) + (lk,) not in banned[f]:
                            break
                        lk = LAYOUTS[(LAYOUTS.index(lk) + 1) % len(LAYOUTS)]
                    v["layout"] = draw_layout(lk, np.random.default_rng([seed, 1]), box)
                    v["id"] = f"{fid}-{lk}-L{level}r{rep}"
                variants.append(v)
    variants.sort(key=lambda v: (v["_order"], SPLIT_INDEX[v["split"]], v["family"]))       # proportional interleaving
    for v in variants:
        del v["_order"]
        if v["split"] in ("train", "val", "test"):
            assert all(split_map[e] == v["split"] for e in v["episodes"]), v["id"]          # the scene-level split
        elif v["split"] == "heldout_final":
            assert all(e in FINAL_POOL for e in v["episodes"]), v["id"]
        else:
            assert all(e in EXCLUDED for e in v["episodes"]) and v.get("layout") and v["kind"] == "two", v["id"]
    assert len({v["id"] for v in variants}) == len(variants)

    manifest = {"name": args.name, "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "batch": args.batch, "seed": args.seed,
                "purpose": args.purpose, "split_map": sv.SPLIT_MAP_NAME, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "allocation": alloc, "levels": fam.LEVELS, "families": list(families.values()), "rollouts": variants}
    if "heldout_synth" in args.splits:
        manifest["layout_share_in_training_two_cube_scenes"] = training_share(bounds, box)
    (HERE / "manifest").mkdir(exist_ok=True)
    path = HERE / "manifest" / f"manifest_{args.name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path.name} ({args.purpose}): {len(families)} template families (family bound to a scene), {len(variants)} variants")
    for split in args.splits:
        vs = [v for v in variants if v["split"] == split]
        fs = [f for f in families.values() if f["split"] == split]
        print(f"  {split:<13} variants {len(vs)}, scenes {len({tuple(v['episodes']) for v in vs})}, template families {len(fs)} "
              f"(fresh scenes {sum(f['fresh_scene'] for f in fs)}), per family {dict(Counter(v['family'] for v in vs))}, "
              f"per level {dict(sorted(Counter(v['level'] for v in vs).items()))}, "
              f"repeats {dict(sorted(Counter(v['params'].get('repeats', 0) for v in vs).items()))}"
              + (f", layouts {dict(Counter(v['layout']['type'] for v in vs))}" if split == "heldout_synth" else ""))
    if "layout_share_in_training_two_cube_scenes" in manifest:
        print(f"  share of these arrangements among the training two-cube scenes: {manifest['layout_share_in_training_two_cube_scenes']}")


if __name__ == "__main__":
    main()
