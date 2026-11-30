#!/usr/bin/env python3
"""Focused checks of round 5 (unittest). Step 1 covers the window labels and the source templates.

    .venv/bin/python 6.training-round-5/checks/run_checks.py

* the windows of a trajectory never overlap, cover every router-executed decision step exactly once and never span a
  step that the router did not execute;
* window lengths and reasons are consistent with the specification (a full window for ``prolonged_no_progress`` unless
  the rollout ends at a stall or the cap; an immediate error only on a window of its own);
* labelling is deterministic;
* every source template sits in the split of its source rollout, its episodes belong to the pool of that split, the
  pools are disjoint, and the readable report lists no test or final template;
* the round 3 dataset on disk still matches the digest stored inside it (previous artifacts preserved).
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R5 = HERE.parent
R3 = R5.parent / "4.training-round-3"
sys.path.insert(0, str(R5))
import labels_v5 as l5  # noqa: E402

SAMPLE_PER_SPLIT = 40      # rollouts read per split for the window checks (sorted order, deterministic)


def sample_runs() -> list[dict]:
    runs = []
    for split in ("train", "val", "test", "final"):
        for path in sorted((R3 / "runs" / split).glob("*/*.json"))[:SAMPLE_PER_SPLIT]:
            runs.append(json.loads(path.read_text()))
    return runs


class WindowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = l5.Params()
        cls.runs = sample_runs()
        cls.labelled = [(run, *l5.label_windows(run, cls.p), l5.trace_of(run, cls.p)) for run in cls.runs]

    def test_windows_tile_the_router_steps(self):
        for run, windows, _, tr in self.labelled:
            states = run["states"]
            router = [i for i, e in enumerate(states) if e.get("labels") and not e.get("settle") and tr.kinds[i] == "router"]
            covered = [i for w in windows for i in range(w.index, w.index + w.length)]
            self.assertEqual(sorted(covered), router, run["id"])
            self.assertEqual(len(covered), len(set(covered)), run["id"])

    def test_lengths_and_reasons(self):
        for run, windows, _, tr in self.labelled:
            for w in windows:
                self.assertTrue(1 <= w.length <= self.p.window, (run["id"], w.step))
                self.assertIn(w.category, l5.CATEGORIES + [l5.AFTER_COMPLETION])
                if w.reason == "prolonged_no_progress":
                    self.assertEqual(w.length, self.p.window, (run["id"], w.step))
                if w.reason.startswith("no_progress_to_terminal"):
                    self.assertGreaterEqual(w.length, self.p.min_terminal)
                    self.assertFalse(run["summary"].get("stable_success"))
                if w.reason_class == "immediate_error":
                    self.assertEqual(w.label, 1)
                    self.assertIn(w.error_type, self.p.error_types)
                    self.assertGreaterEqual(tr.since_external[w.index], self.p.after_external)
                self.assertEqual(w.mask == 1, w.label == -1)
                if w.slow_recovery:
                    self.assertTrue(0 < w.steps_to_progress <= self.p.slow_recovery_steps)

    def test_rules_driven_rollouts_have_no_window(self):
        for run, windows, _, _ in self.labelled:
            if run["driver"] == "rules":
                self.assertEqual(windows, [], run["id"])

    def test_deterministic(self):
        for run, windows, _, _ in self.labelled[:20]:
            again, _ = l5.label_windows(run, self.p)
            self.assertEqual([w.row() for w in windows], [w.row() for w in again])


class TemplateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = json.loads((R5 / "templates" / "source_templates.json").read_text())["templates"]
        cls.manifest = json.loads((R3 / "manifest" / "manifest_v3.json").read_text())

    def test_pools_disjoint(self):
        pools = self.manifest["pools"]
        names = list(pools)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                self.assertFalse(set(pools[names[a]]) & set(pools[names[b]]), (names[a], names[b]))

    def test_template_split_isolation(self):
        pools = {k: set(v) for k, v in self.manifest["pools"].items()}
        split_of = {r["id"]: r["split"] for r in self.manifest["rollouts"]}
        for t in self.templates:
            self.assertEqual(t["split"], split_of[t["source_rollout"]], t["template_id"])
            self.assertTrue(set(t["episodes"]) <= pools[t["split"]], t["template_id"])
            self.assertIn(t["category"], l5.CATEGORIES + [l5.AFTER_COMPLETION])

    def test_report_lists_development_templates_only(self):
        text = (R5 / "templates" / "source_templates.md").read_text()
        for t in self.templates:
            if t["split"] in ("test", "final"):
                self.assertNotIn(t["template_id"], text)
                self.assertNotIn(f"| {t['source_rollout']} |", text)


class PreservationChecks(unittest.TestCase):
    def test_round3_dataset_digest(self):
        d = np.load(R3 / "dataset_v3.npz", allow_pickle=False)
        h = hashlib.sha256()
        for k in ("X", "Y", "seq_obs", "seq_act"):
            h.update(np.ascontiguousarray(d[k]).tobytes())
        self.assertEqual(h.hexdigest(), str(d["sha256"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
