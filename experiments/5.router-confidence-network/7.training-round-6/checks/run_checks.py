#!/usr/bin/env python3
"""Focused checks of round 6 (unittest; reads only, except the temporary files of the standard library).

    .venv/bin/python 7.training-round-6/checks/run_checks.py
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import mechanisms_v6 as mv  # noqa: E402
import sources_v6 as sv  # noqa: E402

l5 = mv.l5
R3 = sv.R3_RUNS / "train"


def load(rel: str) -> dict:
    return json.loads((sv.NET / rel).read_text())


class LiftEvents(unittest.TestCase):
    def test_monotone_descent_has_no_lift(self):
        self.assertEqual(mv.lift_events([0.12 - 0.01 * k for k in range(10)], 0.005), [])

    def test_jitter_below_the_hysteresis_is_ignored(self):
        self.assertEqual(mv.lift_events([0.06, 0.057, 0.06, 0.057, 0.06, 0.057], 0.005), [])

    def test_zigzag_counts_every_lift_after_a_descent(self):
        gz = [0.08, 0.07, 0.08, 0.07, 0.08, 0.07]
        self.assertEqual(mv.lift_events(gz, 0.005), [(1, 2), (3, 4)])

    def test_first_rise_without_descent_is_no_lift(self):
        self.assertEqual(mv.lift_events([0.05, 0.06, 0.07, 0.06, 0.05], 0.005), [])


class Chains(unittest.TestCase):
    @staticmethod
    def att(cube, start, ok):
        a = mv.Attempt(cube=cube, start=start, end=start + 5, started_by="router")
        if ok:
            a.success_at = start + 4
        else:
            a.failed_at, a.failure = start + 3, "closed_empty"
        return a

    def test_failed_then_successful_attempts_form_one_recovered_chain(self):
        c = mv.chains_of([self.att(1, 0, False), self.att(1, 6, False), self.att(1, 12, True)], mv.Params())
        self.assertEqual(len(c), 1)
        self.assertTrue(c[0].recovered)
        self.assertEqual(c[0].span, (0, 16))
        self.assertEqual(c[0].onset, 3)

    def test_single_attempts_are_no_retry(self):
        self.assertEqual(mv.chains_of([self.att(1, 0, True)], mv.Params()), [])
        self.assertEqual(mv.chains_of([self.att(1, 0, False)], mv.Params()), [])

    def test_a_success_ends_the_chain_and_a_cube_change_breaks_it(self):
        c = mv.chains_of([self.att(1, 0, True), self.att(1, 6, False), self.att(2, 12, False), self.att(2, 18, True)], mv.Params())
        self.assertEqual([(x.cube, len(x.attempts), x.recovered) for x in c], [(2, 2, True)])


class TracedCases(unittest.TestCase):
    def test_traced_placement_loop_train_0003(self):
        run = load("4.training-round-3/runs/train/train-0003/train-0003.json")
        ws, _ = l5.label_windows(run)
        tags, info = mv.tag_windows(run, ws)
        roles = {w.index: (t.mechanism, t.role) for w, t in zip(ws, tags)}
        for i in (72, 84, 96):
            self.assertEqual(roles[i], ("placement_loop", "problematic"))
        for i in (60, 108, 120):
            self.assertEqual(roles[i], ("placement_loop", "acceptable"))
        self.assertEqual(roles[0], ("", "other"))
        self.assertEqual(sum(e["loop"] for e in info["episodes"]), 1)

    def test_traced_unrecovered_chain_is_ambiguous_where_negative(self):
        run = load("6.training-round-5/runs/batch1a/val/val-b2-stack_release_offset-1-L2r1/val-b2-stack_release_offset-1-L2r1.json")
        ws, _ = l5.label_windows(run)
        tags, info = mv.tag_windows(run, ws)
        self.assertTrue(any(c["attempts"] >= 40 and not c["recovered"] for c in info["chains"]))
        for w, t in zip(ws, tags):
            if t.mechanism == "grasp_retry" and not w.mask:
                self.assertEqual(t.role, "problematic" if w.label == 1 else "ambiguous")


class Invariance(unittest.TestCase):
    RUNS = ["4.training-round-3/runs/train/train-0003/train-0003.json", "4.training-round-3/runs/train/train-0059/train-0059.json",
            "6.training-round-5/runs/batch2/train/train-b4-pad_edge_grasp-0-L3r1/train-b4-pad_edge_grasp-0-L3r1.json"]

    def test_tagging_changes_neither_the_run_nor_the_windows(self):
        for rel in self.RUNS:
            run = load(rel)
            before = copy.deepcopy(run)
            ws, _ = l5.label_windows(run)
            rows = [w.row() for w in ws]
            tags1, _ = mv.tag_windows(run, ws)
            tags2, _ = mv.tag_windows(run, ws)
            self.assertEqual(run, before)
            self.assertEqual([w.row() for w in ws], rows)
            self.assertEqual([t.__dict__ for t in tags1], [t.__dict__ for t in tags2])

    def test_every_tag_is_known(self):
        for rel in self.RUNS:
            run = load(rel)
            ws, _ = l5.label_windows(run)
            for t in mv.tag_windows(run, ws)[0]:
                self.assertIn(t.mechanism, ("", "grasp_retry", "placement_loop", "placement_progress"))
                self.assertIn(t.role, mv.ROLES)


class Splits(unittest.TestCase):
    def test_source_families_stay_in_one_split(self):
        seen = {}
        for src in sv.sources(["train", "val", "test", "final"], r6_manifests=[p.name for p in sv.R6_RUNS.glob("*") if p.is_dir()]):
            run = sv.load(src)
            if run is None:
                continue
            d = sv.describe(run, src)
            seen.setdefault(d["source_family"], set()).add(d["split"])
        self.assertTrue(all(len(v) == 1 for v in seen.values()), [k for k, v in seen.items() if len(v) > 1][:5])

    def test_reports_list_no_held_out_run(self):
        """Reports of the stored splits (the round 6 split moves old test rollouts into development: ``SplitV6``)."""
        for p in list((HERE / "audit").glob("*.md")) + list((HERE / "audit").glob("instances_*.json")):
            if "split_v6" in p.name:
                continue
            text = p.read_text()
            for word in ('"test-', '"final-', "| test-", "| final-", "/test-", "/final-"):
                self.assertNotIn(word, text, p.name)


class SplitV6(unittest.TestCase):
    """The scene-level split of round 6 (``splits/split_v6.json``)."""

    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((HERE / "splits" / "split_v6.json").read_text())
        cls.map = sv.load_split_map("split_v6")
        cls.runs = []
        for src in sv.sources(["train", "val", "test", "final"]):
            run = sv.load(src)
            if run is not None:
                cls.runs.append(sv.describe(run, src, cls.map))

    def test_only_the_three_moving_pools_are_assigned(self):
        self.assertTrue(all(0 <= e <= 97 for e in self.map))
        self.assertEqual(set(self.map.values()), {"train", "val", "test"})
        self.assertTrue(all(r["split"] == "final" for r in self.runs if r["split_stored"] == "final"))

    def test_pinned_episodes_are_in_train(self):
        self.assertTrue(all(self.map[int(e)] == "train" for e in self.doc["pinned"]))
        self.assertTrue({8, 30} <= {int(e) for e in self.doc["pinned"]})

    def test_a_kept_run_has_all_its_episodes_in_its_split_and_left_out_runs_straddle(self):
        left = set(self.doc["left_out_runs"])
        for r in self.runs:
            if r["split"] is None:
                self.assertEqual(len({self.map[e] for e in r["episodes"]}), 2)
            elif r["split_stored"] != "final":
                self.assertTrue(all(self.map[e] == r["split"] for e in r["episodes"]))
        with_windows = {r["id"] for r in self.runs if r["split"] is None}
        self.assertTrue(left <= with_windows)

    def test_source_families_stay_in_one_split(self):
        seen = {}
        for r in self.runs:
            if r["split"] is not None:
                seen.setdefault(r["source_family"], set()).add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in seen.values()))

    def test_reports_under_the_new_split_list_no_test_or_final_run(self):
        held = {r["id"] for r in self.runs if r["split"] in ("test", "final")}
        for p in list((HERE / "audit").glob("*split_v6*.md")) + list((HERE / "audit").glob("instances_*split_v6*.json")):
            text = p.read_text()
            found = [i for i in held if f'"{i}"' in text or f" {i} " in text or f" {i};" in text or f" {i}," in text]
            self.assertEqual(found, [], p.name)


class DatasetV6(unittest.TestCase):
    """dataset_v6_grasp against the round 5 dataset v5b2: the shared windows are identical, the rows are the role rows."""

    PATH, REF = HERE / "dataset_v6_grasp.npz", sv.NET / "6.training-round-5" / "dataset_v5b2.npz"

    @unittest.skipUnless(PATH.exists() and REF.exists(), "datasets not built")
    def test_shared_windows_are_identical_and_rows_follow_the_roles(self):
        import numpy as np

        a, b = np.load(self.PATH), np.load(self.REF)
        ka = {(r, int(i)): k for k, (r, i) in enumerate(zip(a["rollout"], a["index"]))}
        kb = {(r, int(i)): k for k, (r, i) in enumerate(zip(b["rollout"], b["index"]))}
        common = sorted(set(ka) & set(kb))
        self.assertGreater(len(common), 3000)
        ia, ib = np.array([ka[c] for c in common]), np.array([kb[c] for c in common])
        ca, cb = list(a["label_columns"]), list(b["label_columns"])
        self.assertTrue(np.array_equal(a["X"][ia], b["X"][ib]))
        for c in cb:
            ref = b["Y"][ib, cb.index(c)]
            got = a["Y"][ia, ca.index("outcome_mask_v5" if c == "outcome_mask" else c)]
            self.assertTrue(np.array_equal(got, ref), c)
        self.assertTrue(np.array_equal(a["outcome_reason"][ia], b["outcome_reason"][ib]))
        usable = a["Y"][:, ca.index("outcome_mask")] == 1
        roles = np.isin(a["role_v6"], ["problematic", "acceptable"]) & (a["mechanism_v6"] == "grasp_retry")
        self.assertTrue(np.array_equal(usable, roles & (a["Y"][:, ca.index("outcome_mask_v5")] == 1)))
        self.assertEqual(set(a["split"]), {"train", "val"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
