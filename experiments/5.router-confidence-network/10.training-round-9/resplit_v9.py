#!/usr/bin/env python3
"""Round 9 scene split ``split_v9``: ``split_v6`` with some validation and test episodes moved to train, so that the
problem windows (round 9 run labels, stuck runs left out) fall about 60 % / 20 % / 20 % in train / validation / test.

Rules:

* only whole scenes move (an episode with every run on it); a two-cube run whose two episodes end up in different
  splits is left out of every set (as in ``split_v6``);
* only validation and test episodes move, and only to train; the final pool (101 to 130) and episodes 98 to 100 are
  not in the map and stay unchanged;
* the choice minimises, with a fixed seed: the distance of the window shares to 60 / 20 / 20, the distance of the
  failure-type shares (cube pushed, grip slipped, slow) and of the positive share of every set to those of all sets
  together, and the problem windows lost in two-cube runs left out; validation and test keep at least 8 episodes each;
* test runs are counted only: the output names the moved episodes (they become train scenes) and gives counts.

Output: ``splits/split_v9.json`` (key ``episode_split``, the ``split_v6`` format) and ``splits/split_v9.md``.

    .venv/bin/python 10.training-round-9/resplit_v9.py
"""
from __future__ import annotations

import csv
import datetime
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NET = HERE.parent
SPLIT_V6 = NET / "7.training-round-6" / "splits" / "split_v6.json"
TARGET = {"train": 0.6, "val": 0.2, "test": 0.2}
MAIN = ("cube_pushed", "grip_slipped", "slow")
TYPES = MAIN + ("other",)
NAME = {"cube_pushed": "cube_pushed", "hold_lost_slip": "grip_slipped"}
MIN_EPISODES = 8
SEED = 9


def rows(path: Path) -> list[dict]:
    return [r for r in csv.DictReader(path.open()) if r["run_label"] != "invalid_setup"]


def stuck(r: dict) -> bool:
    return r["scene_kind"] != "single" and int(r["unrecovered_chains"] or 0) > 0 and int(r["longest_chain"] or 0) >= 3


def run_types(r: dict) -> Counter:
    c = Counter()
    for kv in filter(None, r["error_types"].split(";")):
        k, v = kv.split(":")
        c[NAME.get(k, "other")] += int(v)
    c["slow"] += int(r["windows_problem_slow"] or 0)
    return c


def assign(runs: list[dict], emap: dict) -> dict:
    """Per set: counter of failure types, acceptable windows, runs; plus the runs and problem windows left out."""
    out = {s: {"types": Counter(), "acc": 0, "runs": 0, "labels": Counter()} for s in TARGET}
    lost = {"runs": 0, "windows": 0}
    for r in runs:
        s = {emap.get(e, r["split"]) for e in r["episodes"]}
        if len(s) != 1:
            lost["runs"] += 1
            lost["windows"] += sum(r["t"].values())
            continue
        x = out[s.pop()]
        x["types"] += r["t"]
        x["acc"] += r["acc"]
        x["runs"] += 1
        x["labels"][r["run_label"]] += 1
    return {"sets": out, "lost": lost}


def score(a: dict) -> float:
    sets = a["sets"]
    tot = Counter()
    for x in sets.values():
        tot += x["types"]
    w_all = sum(tot.values())
    acc_all = sum(x["acc"] for x in sets.values())
    pos_all = w_all / (w_all + acc_all)
    d = 0.0
    for s, x in sets.items():
        w = sum(x["types"].values())
        d += 10 * ((w / w_all - TARGET[s]) / TARGET[s]) ** 2
        for t in MAIN:
            d += 5 * ((x["types"][t] / w if w else 0) - tot[t] / w_all) ** 2
        d += 5 * ((w / (w + x["acc"]) if w + x["acc"] else 0) - pos_all) ** 2
    return d + 20 * a["lost"]["windows"] / w_all


def main() -> None:
    v6 = {int(k): v for k, v in json.loads(SPLIT_V6.read_text())["episode_split"].items()}
    runs = []
    for r in rows(HERE / "labels" / "run_labels_development.csv") + rows(HERE / "labels" / "run_labels_test.csv"):
        if stuck(r) or r["split"] not in TARGET:
            continue
        runs.append({"episodes": [int(e) for e in r["scene"].split("-")], "split": r["split"], "t": run_types(r),
                     "acc": int(r["windows_acceptable"] or 0), "run_label": r["run_label"]})
    cand = sorted(e for e, s in v6.items() if s in ("val", "test"))
    rng = np.random.default_rng(SEED)

    def emap_of(moved: frozenset) -> dict:
        return {e: ("train" if e in moved else s) for e, s in v6.items()}

    def ok(moved: frozenset) -> bool:
        left = Counter(v6[e] for e in cand if e not in moved)
        return left["val"] >= MIN_EPISODES and left["test"] >= MIN_EPISODES

    best, best_score = frozenset(), score(assign(runs, v6))
    start_score = best_score
    for restart in range(40):
        moved = frozenset(e for e in cand if rng.random() < (0 if restart == 0 else 0.15))
        if not ok(moved):
            continue
        cur = score(assign(runs, emap_of(moved)))
        improved = True
        while improved:
            improved = False
            for e in rng.permutation(cand):
                trial = moved ^ {int(e)}
                if not ok(trial):
                    continue
                s = score(assign(runs, emap_of(trial)))
                if s < cur - 1e-9:
                    moved, cur, improved = trial, s, True
        if cur < best_score:
            best, best_score = moved, cur
    emap = emap_of(best)
    a = assign(runs, emap)
    (HERE / "splits").mkdir(exist_ok=True)
    moved_val = sorted(e for e in best if v6[e] == "val")
    moved_test = sorted(e for e in best if v6[e] == "test")
    json.dump({"version": "split_v9", "generated": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "base": "split_v6",
               "moved_to_train": {"from_val": moved_val, "from_test": moved_test}, "seed": SEED,
               "objective": {"split_v6": round(start_score, 4), "split_v9": round(best_score, 4)},
               "episode_split": {str(e): s for e, s in sorted(emap.items())}},
              (HERE / "splits" / "split_v9.json").open("w"), indent=1)
    w_all = sum(sum(x["types"].values()) for x in a["sets"].values())
    L = [f"# Round 9 split `split_v9` ({datetime.datetime.now():%Y%m%d-%H%M%S})", "",
         f"Base `split_v6`; moved to train: from validation {moved_val}, from test {len(moved_test)} episodes "
         f"{moved_test}. Objective {start_score:.4f} -> {best_score:.4f}. Left out (two-cube runs whose episodes now "
         f"fall in different splits): {a['lost']['runs']} runs, {a['lost']['windows']} problem windows. Stuck runs "
         "are not counted here (held-out set 3).", "",
         "| Set | Episodes | Runs | Problem windows (share) | " + " | ".join(TYPES) + " | Acceptable windows | Positive share |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s, x in a["sets"].items():
        w = sum(x["types"].values())
        L.append(f"| {s} | {sum(v == s for v in emap.values())} | {x['runs']} | {w} ({w / w_all:.0%}) | "
                 + " | ".join(f"{x['types'][t]} ({x['types'][t] / w:.0%})" for t in TYPES)
                 + f" | {x['acc']} | {w / (w + x['acc']):.0%} |")
    (HERE / "splits" / "split_v9.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
