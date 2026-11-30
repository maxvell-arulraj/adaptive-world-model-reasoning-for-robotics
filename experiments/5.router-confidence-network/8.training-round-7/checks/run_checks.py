#!/usr/bin/env python3
"""Focused checks of round 7 (unittest; reads only). Checks on outputs that do not exist yet are skipped.

    .venv/bin/python 8.training-round-7/checks/run_checks.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import families_v7 as fam  # noqa: E402
import sources_v7 as sv  # noqa: E402

MANIFESTS = [p for p in (HERE / "manifest").glob("manifest_*.json")]


class Families(unittest.TestCase):
    def test_every_family_builds_at_every_level_and_hands_over_at_a_grasp(self):
        for name, (builder, kind, yaw, what) in fam.FAMILIES.items():
            for level in (1, 2, 3):
                stages, params = fam.build(name, level, 123)
                self.assertTrue(stages and isinstance(params, dict), name)
                self.assertIn(kind, ("single", "two"))
                self.assertTrue(all("until" in s and "script" in s for s in stages), name)

    def test_strength_grows_with_the_level_for_the_new_families(self):
        for name, key in (("edge_twist_grasp", "offset_cm"), ("high_grasp", "grasp_height_offset_cm"), ("nudge_at_close", "shift_cm")):
            vals = [fam.build(name, level, 5)[1][key] for level in (1, 2, 3)]
            self.assertEqual(vals, sorted(vals), name)


class Manifests(unittest.TestCase):
    @unittest.skipUnless(MANIFESTS, "no manifest yet")
    def test_every_variant_lies_on_scenes_of_its_split_and_ids_are_unique(self):
        split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
        for p in MANIFESTS:
            m = json.loads(p.read_text())
            ids = [v["id"] for v in m["rollouts"]]
            self.assertEqual(len(ids), len(set(ids)), p.name)
            for v in m["rollouts"]:
                self.assertTrue(all(split_map[e] == v["split"] for e in v["episodes"]), v["id"])
            scene_of = {}
            for v in m["rollouts"]:
                scene_of.setdefault(v["family_id"], set()).add(tuple(v["episodes"]))
            self.assertTrue(all(len(s) == 1 for s in scene_of.values()), p.name)

    def test_test_variants_leave_no_outcome_in_the_generation_logs(self):
        for log in (HERE / "runs").glob("*/generation.log") if (HERE / "runs").exists() else []:
            for line in log.read_text().splitlines():
                if "] test-" in line:
                    self.assertNotIn("windows", line)
                    self.assertNotIn("setup_valid", line)


class Selection(unittest.TestCase):
    PATH = HERE / "manifest" / "selection_main.json"

    @unittest.skipUnless(PATH.exists(), "selection not made yet")
    def test_the_fixed_rule_was_applied(self):
        s = json.loads(self.PATH.read_text())
        passing = [f for f, v in s["stats"].items() if v["problem_runs"] >= 1]
        self.assertEqual(sorted(set(s["kept"]) - set(s["fallback"])), sorted(passing))
        for f in s["kept"]:
            v = s["stats"][f]
            self.assertAlmostEqual(s["weights"][f], 1 + 3 * v["problem_runs"] / max(1, v["valid"]))
        if len(passing) >= 4:
            self.assertEqual(s["fallback"], [])


class Reports(unittest.TestCase):
    def test_audits_list_no_test_run(self):
        test_ids = set()
        for p in (HERE / "manifest").glob("manifest_*.json"):
            test_ids |= {v["id"] for v in json.loads(p.read_text())["rollouts"] if v["split"] == "test"}
        for p in (HERE / "audit").glob("*") if (HERE / "audit").exists() else []:
            text = p.read_text()
            self.assertFalse([i for i in test_ids if i in text], p.name)


class Dataset(unittest.TestCase):
    PATH, REF = HERE / "dataset_v7_grasp.npz", HERE.parent / "7.training-round-6" / "dataset_v6_grasp.npz"

    @unittest.skipUnless(PATH.exists() and REF.exists(), "dataset not built yet")
    def test_round6_windows_are_unchanged_and_rows_follow_the_roles(self):
        a, b = np.load(self.PATH), np.load(self.REF)
        ka = {(r, int(i)): k for k, (r, i) in enumerate(zip(a["rollout"], a["index"]))}
        kb = {(r, int(i)): k for k, (r, i) in enumerate(zip(b["rollout"], b["index"]))}
        self.assertTrue(set(kb) <= set(ka))
        ia, ib = np.array([ka[c] for c in sorted(kb)]), np.array([kb[c] for c in sorted(kb)])
        self.assertTrue(np.array_equal(a["X"][ia], b["X"][ib]))
        self.assertTrue(np.array_equal(a["Y"][ia], b["Y"][ib]))
        self.assertTrue(np.array_equal(a["outcome_reason"][ia], b["outcome_reason"][ib]))
        cols = list(a["label_columns"])
        usable = a["Y"][:, cols.index("outcome_mask")] == 1
        roles = np.isin(a["role_v6"], ["problematic", "acceptable"]) & (a["mechanism_v6"] == "grasp_retry") & (a["Y"][:, cols.index("outcome_mask_v5")] == 1)
        self.assertTrue(np.array_equal(usable, roles))
        self.assertEqual(set(a["split"]), {"train", "val"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
