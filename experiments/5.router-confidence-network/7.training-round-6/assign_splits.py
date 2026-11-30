#!/usr/bin/env python3
"""Reassign the episodes of the train, validation and test pools to the round 6 splits, by scene, before training.

Why: under the round 5 split, one source family holds 40 % of the problematic grasp-retry windows of validation and
another 37 % of the problematic loop windows, and the test pool holds only round 3 rollouts (2 to 5 problematic runs
per mechanism), because round 5 generated variants on the train and validation pools only.

Rules, all fixed before any round 6 network is trained:

1. **The unit is the scene (episode), never the run.** Every run follows its episodes; a two-cube run takes cube 1
   and the target from its first episode and cube 2 from its second, so it is kept only when both episodes fall in
   the same split. A two-cube run whose episodes fall apart is left out of round 6 (listed in the output).
2. **The final pool (episodes 101 to 130) and the closed-loop episodes (98 to 100) are not touched.** Only episodes
   of the old train, validation and test pools (0 to 97) move.
3. **Pinned to train**: the episodes of the traced runs the detectors were set on (8 and 30), and the episodes of
   every source family whose problematic windows of one mechanism exceed ``heavy_share`` of the windows that one
   held-out split is expected to hold (``target`` share of the total), so that no single family dominates validation
   or test.
4. **Search**: simulated annealing over the free episodes with fixed seeds (one start from the old split, the others
   random), minimizing a fixed objective built from counts only: for each mechanism, the deviation of the problematic
   runs, the problematic source families and the acceptable runs of each split from the target shares; the shortfall
   against the coverage criteria of the audit in validation and test; the share of the problematic windows held by
   the largest source family above 25 % in validation and test; the number of episodes per split; the runs left out
   (problematic runs weighted three times). The best assignment over all starts is written.

Output: ``splits/split_v6.json`` (episode to split, pins, left-out runs, objective, per-split summary) and
``splits/split_v6.md``.

    .venv/bin/python 7.training-round-6/assign_splits.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_mechanisms as am  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v6 as sv  # noqa: E402

SPLITS = ("train", "val", "test")
TARGET = {"train": 0.6, "val": 0.2, "test": 0.2}
TRACED_EPISODES = (8, 30)          # train-0003 and train-0140: the traces the genuine-progress rule was set on
WEIGHTS = {"problem_runs": 2.0, "problem_families": 2.0, "acceptable_runs": 1.0, "episodes": 0.5, "coverage": 1.0, "concentration": 10.0,
           "lost_runs": 1.0, "lost_problem_runs": 3.0}


def groups_of(rows: list[dict]) -> dict:
    """Per episode set (one single-cube scene or one two-cube pair): runs, and per mechanism the problematic and acceptable runs and windows per family."""
    g = defaultdict(lambda: {"runs": set(), "old_split": None, **{m: {"problem_runs": set(), "acceptable_runs": set(), "family_windows": Counter()} for m in am.MECH}})
    for r in rows:
        k = tuple(r["episodes"])
        g[k]["runs"].add(r["id"])
        g[k]["old_split"] = r["split"]
        m = am.mechanism_of(r["mechanism_tag"])
        if not m:
            continue
        if r["role"] == "problematic":
            g[k][m]["problem_runs"].add(r["id"])
            g[k][m]["family_windows"][r["source_family"]] += 1
        elif r["role"] == "acceptable":
            g[k][m]["acceptable_runs"].add(r["id"])
    return {k: {"runs": len(v["runs"]), "old_split": v["old_split"],
                **{m: {"problem_runs": len(v[m]["problem_runs"]), "acceptable_runs": len(v[m]["acceptable_runs"]), "family_windows": dict(v[m]["family_windows"])}
                   for m in am.MECH}} for k, v in g.items()}


def summary(assign: dict, groups: dict) -> dict:
    s = {sp: {"episodes": sum(1 for v in assign.values() if v == sp), "runs": 0, **{m: {"problem_runs": 0, "acceptable_runs": 0, "family_windows": Counter()}
                                                                                    for m in am.MECH}} for sp in SPLITS}
    lost = {"runs": 0, **{m: 0 for m in am.MECH}}
    for k, g in groups.items():
        sps = {assign[e] for e in k}
        if len(sps) > 1:
            lost["runs"] += g["runs"]
            for m in am.MECH:
                lost[m] += g[m]["problem_runs"]
            continue
        sp = sps.pop()
        s[sp]["runs"] += g["runs"]
        for m in am.MECH:
            s[sp][m]["problem_runs"] += g[m]["problem_runs"]
            s[sp][m]["acceptable_runs"] += g[m]["acceptable_runs"]
            s[sp][m]["family_windows"].update(g[m]["family_windows"])
    for sp in SPLITS:
        for m in am.MECH:
            fw = s[sp][m]["family_windows"]
            tot = sum(fw.values())
            s[sp][m]["problem_windows"] = tot
            s[sp][m]["problem_families"] = len(fw)
            s[sp][m]["top_family_share"] = max(fw.values()) / tot if tot else 0.0
    return {"splits": s, "lost": lost}


def objective(assign: dict, groups: dict, totals: dict) -> float:
    sm = summary(assign, groups)
    s, lost = sm["splits"], sm["lost"]
    w, f = WEIGHTS, 0.0
    for m in am.MECH:
        for key, wk in (("problem_runs", "problem_runs"), ("problem_families", "problem_families"), ("acceptable_runs", "acceptable_runs")):
            tot = sum(s[sp][m][key] for sp in SPLITS)
            if tot:
                f += w[wk] * sum(abs(s[sp][m][key] - TARGET[sp] * tot) for sp in SPLITS) / tot
        for sp in ("val", "test"):
            c = am.CRITERIA[sp]
            f += w["coverage"] * (max(0, c["runs"] - s[sp][m]["problem_runs"]) / c["runs"] + max(0, c["families"] - s[sp][m]["problem_families"]) / c["families"])
            f += w["concentration"] * max(0.0, s[sp][m]["top_family_share"] - c["top_family_share"])
    n_ep = len(assign)
    f += w["episodes"] * sum(abs(s[sp]["episodes"] - TARGET[sp] * n_ep) for sp in SPLITS) / n_ep
    f += w["lost_runs"] * lost["runs"] / totals["runs"] + w["lost_problem_runs"] * sum(lost[m] for m in am.MECH) / totals["problem_runs"]
    return f


def anneal(start: dict, free: list, groups: dict, totals: dict, rng: random.Random, iters: int) -> tuple[dict, float]:
    cur, fc = dict(start), objective(start, groups, totals)
    best, fb = dict(cur), fc
    t0, t1 = 0.05, 0.0005
    for it in range(iters):
        t = t0 * (t1 / t0) ** (it / max(1, iters - 1))
        e = rng.choice(free)
        old = cur[e]
        cur[e] = rng.choice([sp for sp in SPLITS if sp != old])
        fn = objective(cur, groups, totals)
        if fn <= fc or rng.random() < math.exp((fc - fn) / t):
            fc = fn
            if fn < fb:
                best, fb = dict(cur), fn
        else:
            cur[e] = old
    return best, fb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--starts", type=int, default=6, help="annealing starts: the old split, then random assignments")
    parser.add_argument("--iters", type=int, default=12000)
    parser.add_argument("--heavy-share", type=float, default=0.25)
    args = parser.parse_args()
    p, lp = mv.Params(), mv.l5.Params()
    rows, _ = am.collect(sv.sources(list(SPLITS)), p, lp)
    groups = groups_of(rows)
    episodes = sorted({e for k in groups for e in k})
    assert all(0 <= e <= 97 for e in episodes), "only the train, validation and test pools move"
    old = {e: next(g["old_split"] for k, g in groups.items() if e in k) for e in episodes}
    totals = {"runs": sum(g["runs"] for g in groups.values()), "problem_runs": sum(g[m]["problem_runs"] for g in groups.values() for m in am.MECH)}

    pins, why = set(TRACED_EPISODES), {e: "traced run" for e in TRACED_EPISODES}
    for m in am.MECH:
        total_w = sum(sum(g[m]["family_windows"].values()) for g in groups.values())
        limit = args.heavy_share * TARGET["val"] * total_w
        fam_eps, fam_w = defaultdict(set), Counter()
        for k, g in groups.items():
            for fam, n in g[m]["family_windows"].items():
                fam_eps[fam].update(k)
                fam_w[fam] += n
        for fam, n in fam_w.items():
            if n > limit:
                for e in fam_eps[fam]:
                    pins.add(e)
                    why.setdefault(e, f"heavy family {fam} ({n} problematic {m} windows > {limit:.1f})")
    free = [e for e in episodes if e not in pins]

    rng = random.Random(args.seed)
    results = []
    for k in range(args.starts):
        start = {e: ("train" if e in pins else (old[e] if k == 0 else rng.choice(SPLITS))) for e in episodes}
        best, fb = anneal(start, free, groups, totals, random.Random(args.seed * 1000 + k), args.iters)
        results.append((fb, k, best))
        print(f"start {k} ({'old split' if k == 0 else 'random'}): objective {fb:.4f}")
    fb, k_best, best = min(results, key=lambda x: (x[0], x[1]))
    sm = summary(best, groups)
    left_out = sorted({r["id"] for r in rows if len({best[e] for e in r["episodes"]}) > 1})
    pools = json.loads((sv.NET / "4.training-round-3" / "manifest" / "manifest_v3.json").read_text())["pools"]
    no_window = {e: sp for sp in SPLITS for e in pools[sp] if e not in best}      # no window in any run: the stored split is kept
    best.update(no_window)
    old.update(no_window)
    episodes = sorted(best)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = {"version": "split_v6", "generated": stamp, "args": vars(args), "target": TARGET, "weights": WEIGHTS, "criteria": am.CRITERIA,
           "mechanism_params": p.record(), "objective": fb, "best_start": k_best, "starts": [{"start": k, "objective": f} for f, k, _ in results],
           "episode_split": {str(e): best[e] for e in episodes}, "old_split": {str(e): old[e] for e in episodes},
           "pinned": {str(e): why[e] for e in sorted(pins)}, "unchanged_pools": {"final": "episodes 101 to 130", "excluded": "episodes 98 to 100"},
           "no_window_episodes": {str(e): sp for e, sp in sorted(no_window.items())},
           "left_out_runs": left_out, "summary": {sp: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for sp, v in sm["splits"].items()},
           "lost": sm["lost"]}
    for sp in SPLITS:
        for m in am.MECH:
            out["summary"][sp][m] = {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in sm["splits"][sp][m].items()}
    d = HERE / "splits"
    d.mkdir(exist_ok=True)
    (d / "split_v6.json").write_text(json.dumps(out, indent=1))

    moved = Counter((old[e], best[e]) for e in episodes)
    L = [f"# Round 6 split `split_v6` ({stamp})", "",
         f"Objective {fb:.4f} (start {k_best}); {len(episodes) - len(no_window)} episodes reassigned by scene, {len(pins)} pinned to train, "
         f"{len(no_window)} without any window kept in their stored split ({', '.join(f'{e} {s}' for e, s in sorted(no_window.items()))}), "
         f"{len(left_out)} two-cube runs left out (their episodes fall in different splits). Final pool and episodes 98 to 100 unchanged.", "",
         "| Split | Episodes | Runs | grasp_retry problematic runs / families / windows (largest family share) / acceptable runs | "
         "placement_loop problematic runs / families / windows (largest family share) / acceptable runs |", "|---|---|---|---|---|"]
    for sp in SPLITS:
        v = sm["splits"][sp]
        cells = [f"{v[m]['problem_runs']} / {v[m]['problem_families']} / {v[m]['problem_windows']} ({100 * v[m]['top_family_share']:.0f} %) / {v[m]['acceptable_runs']}"
                 for m in am.MECH]
        L.append(f"| {sp} | {v['episodes']} | {v['runs']} | {cells[0]} | {cells[1]} |")
    L += ["", f"Left out: {sm['lost']['runs']} runs, of which problematic grasp_retry {sm['lost']['grasp_retry']}, placement_loop {sm['lost']['placement_loop']}.",
          "", "Episodes per old split -> new split: " + ", ".join(f"{a} -> {b}: {n}" for (a, b), n in sorted(moved.items())), "",
          "Pinned to train: " + "; ".join(f"{e} ({why[e]})" for e in sorted(pins)), "",
          "| New split | Episodes |", "|---|---|"]
    for sp in SPLITS:
        L.append(f"| {sp} | {', '.join(str(e) for e in episodes if best[e] == sp)} |")
    (d / "split_v6.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
