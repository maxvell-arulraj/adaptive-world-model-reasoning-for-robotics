#!/usr/bin/env python3
"""Balancing report after the overnight generation: what every set holds, and the balancing options, from the per-run
labels only (``labels/run_labels_development.csv`` and ``run_labels_test.csv`` of round 9; the synthetic set from
round 8's ``run_labels_heldout_synth.csv``). Test and held-out runs are counted, never listed. Output:
``balance_report.md``.

Facts the options rest on:

* the training rows of the networks are the problematic and acceptable windows of the grasp retries (round 6 roles);
  a run without a failed grasp has no such window, so adding or dropping clean successes changes no row;
* ``train_r3.py`` already balances positives against negatives (``pos_weight``) and caps long runs
  (``--rollout-cap``); it has no weight per failure type.

Options reported:

* **A, as is**: every run of every set;
* **B, type weights in training**: each positive row of the training set weighted so that cube pushed, grip slipped
  and slow carry the same total weight (other kept at 1); validation and test unchanged, scored per failure type;
* **C, the same positive share in validation and test as in training**: recovered runs (acceptable windows only, no
  failure) left out at random (fixed seed) from the set whose positive share is lower than the training one; the number
  of runs and windows left out is reported, no run is named for test.

    .venv/bin/python 10.training-round-9/balance_report.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R8 = HERE.parent / "9.training-round-8"
TYPES = ("cube_pushed", "grip_slipped", "slow", "other")
NAME = {"cube_pushed": "cube_pushed", "hold_lost_slip": "grip_slipped"}
LABELS = ("no_failed_grasp", "recovered", "true_failure_fast", "true_failure_slow")


def rows(path: Path) -> list[dict]:
    return [r for r in csv.DictReader(path.open()) if r["run_label"] != "invalid_setup"] if path.exists() else []


def stuck(r: dict) -> bool:
    return r["scene_kind"] != "single" and int(r["unrecovered_chains"] or 0) > 0 and int(r["longest_chain"] or 0) >= 3


def types(r: dict) -> Counter:
    c = Counter()
    for kv in filter(None, r["error_types"].split(";")):
        k, v = kv.split(":")
        c[NAME.get(k, "other")] += int(v)
    c["slow"] += int(r["windows_problem_slow"] or 0)
    return c


def n(r: dict, col: str) -> int:
    return int(r[col] or 0)


def summary(rs: list[dict]) -> dict:
    c = sum((types(r) for r in rs), Counter())
    acc = sum(n(r, "windows_acceptable") for r in rs)
    pos = sum(c.values())
    return {"runs": len(rs), "labels": Counter(r["run_label"] for r in rs), "types": c, "pos": pos, "acc": acc,
            "unclear": sum(n(r, "windows_unclear") for r in rs), "share": pos / (pos + acc) if pos + acc else 0.0}


def pct(a: float, b: float) -> str:
    return f"{a / b:.0%}" if b else "-"


def main() -> None:
    dev, test = rows(HERE / "labels" / "run_labels_development.csv"), rows(HERE / "labels" / "run_labels_test.csv")
    synth = [r for r in rows(R8 / "labels" / "run_labels_heldout_synth.csv") if r["manifest"] == "r8_heldout_synth2"]
    sets = {"train": [r for r in dev if r["split"] == "train" and not stuck(r)],
            "val": [r for r in dev if r["split"] == "val" and not stuck(r)],
            "test": [r for r in test if not stuck(r)],
            "stuck": [r for r in dev + test if stuck(r)],
            "synthetic two-cube": synth}
    s = {k: summary(v) for k, v in sets.items()}
    L = ["# Balancing report", "", "Counts only for test and the held-out sets.", "",
         "## What every set holds", "",
         "| Set | Runs | " + " | ".join(LABELS) + " | Problem windows | Acceptable windows | Positive share | Unclear windows |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in s.items():
        L.append(f"| {k} | {x['runs']} | " + " | ".join(str(x["labels"][lb]) for lb in LABELS)
                 + f" | {x['pos']} | {x['acc']} | {x['share']:.0%} | {x['unclear']} |")
    L += ["", "Problem windows by failure type:", "", "| Set | " + " | ".join(TYPES) + " | Total |", "|---|---|---|---|---|---|"]
    for k, x in s.items():
        L.append(f"| {k} | " + " | ".join(f"{x['types'][t]} ({pct(x['types'][t], x['pos'])})" for t in TYPES) + f" | {x['pos']} |")

    tr = s["train"]
    main3 = [t for t in TYPES[:3] if tr["types"][t]]
    target = sum(tr["types"][t] for t in main3) / len(main3)
    L += ["", "## Option B: type weights in training", "",
          "Weight of one positive training row per failure type, so that the three main types carry the same total weight "
          f"({target:.0f} weighted windows each; `other` kept at 1):", "", "| Type | Windows | Weight |", "|---|---|---|"]
    for t in main3:
        L.append(f"| {t} | {tr['types'][t]} | {target / tr['types'][t]:.2f} |")

    L += ["", "## Option C: the training positive share in validation and test", "",
          f"Training positive share: {tr['share']:.0%}. Recovered runs left out at random (seed 9) where the share is lower:", "",
          "| Set | Positive share now | Recovered runs | Left out | Acceptable windows left out | Positive share after |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(9)
    for k in ("val", "test"):
        x = s[k]
        rec = [r for r in sets[k] if r["run_label"] == "recovered"]
        order = [rec[i] for i in rng.permutation(len(rec))]
        acc, out, out_w = x["acc"], 0, 0
        while x["share"] < tr["share"] and out < len(order) and x["pos"] / (x["pos"] + acc) < tr["share"]:
            w = n(order[out], "windows_acceptable")
            acc, out, out_w = acc - w, out + 1, out_w + w
        L.append(f"| {k} | {x['share']:.0%} | {len(rec)} | {out} | {out_w} | {x['pos'] / (x['pos'] + acc):.0%} |")
    (HERE / "balance_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
