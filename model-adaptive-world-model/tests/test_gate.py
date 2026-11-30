#!/usr/bin/env python3
"""Focused test of the confidence gate: the on-line path reproduces the training rows of round 9.

Every round 9 run (``10.training-round-9/runs/night*``) that has rows in ``dataset_v9_grasp.npz`` (train and validation
splits only) is replayed state by state through the on-line path of the adaptive reasoning system's loop:
``SummaryTracker.observe(entry)`` at every visited state, ``confidence_net.build_features`` from the stored entry and
proposal, ``HistoryBuffer.update(observation, executed action)`` after every executed step, ``ConfidenceGate.judge``.
At every dataset row of that run the test compares, with the dataset columns:

1. the 71 features of schema v3 (exact);
2. the four causal summaries (exact);
3. the history window of 16 items and its length (exact);
4. the gate score of the on-line path against the score of the same row scored offline from the dataset arrays
   (``ConfidenceGate.score_many``), absolute difference below 1e-5;

plus 5. the decision rule (reject = score at or above the threshold and in scope; ``scope=all`` vs ``grasp``) and
6. the grasp-phase scope covers every training row (the rows are grasp-retry windows by construction); the share of
   rows inside the narrower retry scope is reported (problematic and acceptable rows apart).

Runs in the test 9 venv (the one of the adaptive reasoning system's loop):

    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python tests/test_gate.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from adaptive_wm import gate as G  # noqa: E402
from adaptive_wm import paths  # noqa: E402

cn, hn = G.cn, G.hn


def load_rows(dataset: Path) -> dict:
    d = np.load(dataset, allow_pickle=False)
    cols = list(d["label_columns"])
    Y = d["Y"]
    usable = Y[:, cols.index("outcome_mask")] == 1
    out = {k: d[k] for k in ("X", "rollout", "manifest", "split", "split_stored", "index", "seq_index", "seq_offset", "seq_len", "seq_obs", "seq_act")}
    out["usable"] = usable
    out["y"] = Y[:, cols.index("outcome")].astype(int)
    out["summaries"] = np.stack([Y[:, cols.index(c)] for c in G.SUMMARY_COLUMNS], axis=1)
    return out


def run_path(rollout: str, split_stored: str) -> Path:
    manifest, rid = rollout.split("/", 1)
    return paths.R9 / "runs" / manifest[len("r9_"):] / split_stored / rid / f"{rid}.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-run", type=Path, default=paths.DEFAULT_GATE_RUN)
    parser.add_argument("--max-runs", type=int, default=0, help="0 = every round 9 run with rows")
    args = parser.parse_args()
    t0 = time.perf_counter()
    gate = G.ConfidenceGate(args.gate_run, "smooth10", scope="all")
    d = load_rows(paths.R9 / "dataset_v9_grasp.npz")
    items = np.concatenate([d["seq_obs"], d["seq_act"]], axis=1).astype(np.float32)
    rows_of = defaultdict(list)
    for r in np.where(d["usable"])[0]:
        if str(d["manifest"][r]).startswith("r9_"):
            rows_of[(str(d["rollout"][r]), str(d["split_stored"][r]))].append(int(r))
    keys = sorted(rows_of)[: args.max_runs or None]
    checked, worst = 0, {"features": 0.0, "summaries": 0.0, "window": 0.0, "score": 0.0}
    fails: list[str] = []
    scope_rows = 0
    retry_rows, label_rows = [0, 0], [0, 0]
    for rollout, split_stored in keys:
        run = json.loads(run_path(rollout, split_stored).read_text())
        states = run["states"]
        two = run["scene"] == "two"
        want = {int(d["index"][r]): r for r in rows_of[(rollout, split_stored)]}
        gate.reset()
        last_live = max(i for i, e in enumerate(states) if not e.get("settle"))
        for i in range(last_live + 1):
            e = states[i]
            gate.observe(e)
            if i in want:
                r = want[i]
                rt = e["router"]
                ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
                f71 = cn.build_features(e, rt["fingers"], rt["next_action"], rt.get("movement_answers"), G.SCHEMA, ctx)
                j = gate.judge(f71)
                s_on = np.asarray([j["summaries"][c] for c in G.SUMMARY_COLUMNS], np.float32)
                w_on, n_on = gate.buffer.window()
                si = int(d["seq_index"][r])
                seq = items[int(d["seq_offset"][si]): int(d["seq_offset"][si]) + int(d["seq_len"][si])]
                w_off, n_off = hn.window_of(seq, i, gate.history_len)
                x_off = np.concatenate([d["X"][r], d["summaries"][r]])[None, :]
                p_off, _ = gate.score_many(x_off, w_off[None], np.asarray([n_off]))
                diffs = {"features": float(np.abs(f71 - d["X"][r]).max()), "summaries": float(np.abs(s_on - d["summaries"][r]).max()),
                         "window": float(np.abs(w_on - w_off).max()) + float(n_on != n_off), "score": abs(j["score"] - float(p_off[0]))}
                for k, v in diffs.items():
                    worst[k] = max(worst[k], v)
                tol = {"features": 0.0, "summaries": 0.0, "window": 0.0, "score": 1e-5}
                bad = [k for k in diffs if diffs[k] > tol[k]]
                if bad:
                    fails.append(f"{rollout} index {i}: {', '.join(f'{k} {diffs[k]:.3g}' for k in bad)}")
                scope_rows += int(j["in_grasp_phase"])
                lab = int(d["y"][r])
                retry_rows[lab] += int(j["in_retry"])
                label_rows[lab] += 1
                checked += 1
            if "action" in e:
                ctx = cn.default_context(e, two_cube=two, handling_cube_2=two and e.get("current_cube") == 2)
                gate.update(cn.build_observation(e, e["router"]["fingers"], G.SCHEMA, ctx), e["action"]["values"])
    print(f"replayed {len(keys)} round 9 runs, {checked} dataset rows checked in {time.perf_counter() - t0:.1f} s")
    print("largest differences: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))
    print(f"rows inside the grasp-phase scope: {scope_rows} of {checked}")
    print(f"rows inside the retry scope: {sum(retry_rows)} of {checked} (problematic {retry_rows[1]} of {label_rows[1]}, "
          f"acceptable {retry_rows[0]} of {label_rows[0]})")

    # decision rule on synthetic scores
    rule_ok = True
    g = G.ConfidenceGate(args.gate_run, "smooth10", threshold=0.5, scope="grasp")
    g.reset()
    entry = json.loads(run_path(*keys[0]).read_text())["states"][0]
    g.observe(entry)
    for score, in_scope, scope, expect in ((0.7, True, "grasp", "reject"), (0.7, False, "grasp", "accept"), (0.3, True, "grasp", "accept"),
                                           (0.7, False, "all", "reject"), (0.5, True, "grasp", "reject")):
        g.scope = scope
        g.last_summaries["in_grasp_phase"] = in_scope
        g.score_many = lambda x, w=None, n=None, s=score: (np.asarray([s]), np.asarray([0.0]))   # noqa: E731
        got = g.judge(np.zeros(71, np.float32))["decision"]
        rule_ok &= got == expect
        print(f"decision rule: score {score} in scope {in_scope} scope {scope} -> {got} (expected {expect})")
    ok = not fails and rule_ok and checked > 0 and scope_rows == checked
    for f in fails[:20]:
        print("FAIL", f)
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
