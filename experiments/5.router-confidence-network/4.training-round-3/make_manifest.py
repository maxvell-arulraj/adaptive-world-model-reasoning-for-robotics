"""Write the deterministic rollout manifest of round 3 before any generation.

Every rollout is assigned to a split through the episode pools of round 1 (decision 7 of the experiment README):
train = episodes 0 to 41 and 71 to 89, validation = 42 to 50 and 90 to 97, test = 51 to 70. A two-cube scene draws
both of its episodes from one pool, so no constituent episode crosses a split. Episodes 98 to 100 stay out of every
dataset: they are the closed-loop scenes of tests 10 and 14. A fresh pool of never-used episodes (``--fresh``, 101 and
up, prepared by ``prepare_episodes.py``) forms the ``final`` split: a final-evaluation pool that no router test and
no training round ever touched.

Per rollout the manifest fixes the scene kind (single or two cubes), the episodes, the driver (router or rules), the
perturbation plan with its severity, and a seed. Everything is drawn from one generator seeded by ``--seed``, so the
same arguments give the same manifest. The generator only reads this file.

    .venv/bin/python 4.training-round-3/make_manifest.py --name v3 --rollouts 500 --final-rollouts 40 --fresh 101-130
"""
from __future__ import annotations

import argparse
import datetime
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POOLS = {"train": list(range(0, 42)) + list(range(71, 90)), "val": list(range(42, 51)) + list(range(90, 98)), "test": list(range(51, 71))}
CLOSED_LOOP_EPISODES = [98, 99, 100]
PLANS = {   # plan name: (injections, weight)
    "control": ([], 0.14),
    "early_close": (["early_close"], 0.11),
    "offcentre_close": (["offcentre_close"], 0.10),
    "drop": (["drop"], 0.09),
    "nudge_cube": (["nudge_cube"], 0.07),
    "target_offset": (["target_offset"], 0.07),
    "descent_drift": (["descent_drift"], 0.08),
    "repeated_close": (["repeated_close"], 0.07),
    "early_close+drop": (["early_close", "drop"], 0.06),
    "offcentre_close+descent_drift": (["offcentre_close", "descent_drift"], 0.05),
    "nudge_cube+offcentre_close": (["nudge_cube", "offcentre_close"], 0.05),
    "drop+target_offset": (["drop", "target_offset"], 0.04),
    "repeated_close+drop": (["repeated_close", "drop"], 0.04),
    "early_close+descent_drift": (["early_close", "descent_drift"], 0.03),
}
SEVERITIES = {"mild": 0.30, "moderate": 0.45, "severe": 0.25}
YAW_OPTIONS = {"geometric": 0.7, "none": 0.3}   # the approach yaw command: aligned grasps, or the misaligned grasps of tests 9 to 13


def parse_range(text: str | None) -> list[int]:
    if not text:
        return []
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def draw(rng: np.random.Generator, table: dict[str, float]) -> str:
    names, weights = list(table), np.asarray(list(table.values()), dtype=float)
    return names[int(rng.choice(len(names), p=weights / weights.sum()))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="v3")
    parser.add_argument("--rollouts", type=int, default=500, help="rollouts over the train, val and test pools")
    parser.add_argument("--split-fractions", type=float, nargs=3, default=[0.65, 0.15, 0.20], metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--final-rollouts", type=int, default=40, help="rollouts of the fresh final pool (0 without --fresh)")
    parser.add_argument("--fresh", default=None, help="fresh episodes of the final pool, e.g. 101-130 (prepared by prepare_episodes.py)")
    parser.add_argument("--two-cube-fraction", type=float, default=0.2)
    parser.add_argument("--router-fraction", type=float, default=0.7, help="share of rollouts driven by the router (the rest by the rules)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=HERE / "manifest")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    pools = {k: list(v) for k, v in POOLS.items()}
    fresh = parse_range(args.fresh)
    if fresh:
        used = set(sum(pools.values(), [])) | set(CLOSED_LOOP_EPISODES)
        clash = sorted(set(fresh) & used)
        if clash:
            parser.error(f"fresh episodes overlap the established pools: {clash}")
        pools["final"] = fresh
    fractions = np.asarray(args.split_fractions) / sum(args.split_fractions)
    counts = {s: int(round(args.rollouts * f)) for s, f in zip(("train", "val", "test"), fractions)}
    counts["train"] += args.rollouts - sum(counts.values())
    if fresh:
        counts["final"] = args.final_rollouts

    rollouts = []
    for split, n in counts.items():
        pool = pools[split]
        order = list(rng.permutation(pool))   # round-robin over the pool so that every episode is used before any repeats
        for i in range(n):
            kind = "two" if rng.random() < args.two_cube_fraction and len(pool) >= 2 else "single"
            ep = int(order[i % len(order)])
            if kind == "two":
                other = int(rng.choice([e for e in pool if e != ep]))
                episodes = [ep, other]
            else:
                episodes = [ep]
            plan = draw(rng, {k: v[1] for k, v in PLANS.items()})
            rollouts.append({"id": f"{split}-{i:04d}", "split": split, "kind": kind, "episodes": episodes,
                             "driver": "router" if rng.random() < args.router_fraction else "rules",
                             "plan_name": plan, "plan": list(PLANS[plan][0]), "severity": draw(rng, SEVERITIES), "yaw": draw(rng, YAW_OPTIONS),
                             "seed": int(rng.integers(0, 2**31 - 1))})
    for r in rollouts:   # the split isolation rule, checked on the manifest itself
        assert all(e in pools[r["split"]] for e in r["episodes"]), r
        assert not any(e in CLOSED_LOOP_EPISODES for e in r["episodes"]), r

    manifest = {"name": args.name, "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "seed": args.seed, "args": vars(args) | {"out_dir": str(args.out_dir)},
                "pools": pools, "closed_loop_episodes": CLOSED_LOOP_EPISODES, "plans": {k: v[0] for k, v in PLANS.items()},
                "plan_weights": {k: v[1] for k, v in PLANS.items()}, "severity_weights": SEVERITIES, "yaw_weights": YAW_OPTIONS, "counts": counts, "rollouts": rollouts}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"manifest_{args.name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path}: {len(rollouts)} rollouts")
    for split in counts:
        rs = [r for r in rollouts if r["split"] == split]
        print(f"  {split:<6} {len(rs):>4} rollouts, episodes {len(set(e for r in rs for e in r['episodes']))}/{len(pools[split])} used, "
              f"two-cube {sum(r['kind'] == 'two' for r in rs)}, router-driven {sum(r['driver'] == 'router' for r in rs)}, "
              f"yaw none {sum(r['yaw'] == 'none' for r in rs)}, plans {dict(Counter(r['plan_name'] for r in rs))}")


if __name__ == "__main__":
    main()
