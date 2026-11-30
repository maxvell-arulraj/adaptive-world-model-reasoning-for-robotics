#!/usr/bin/env python3
"""Focused checks of round 8 (unittest; reads only). Checks on outputs that do not exist yet are skipped.

    .venv/bin/python 9.training-round-8/checks/run_checks.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
import families_v8 as fam  # noqa: E402
import sources_v7 as sv  # noqa: E402

MANIFESTS = sorted((HERE / "manifest").glob("manifest_*.json")) if (HERE / "manifest").exists() else []


class Families(unittest.TestCase):
    def test_every_family_has_its_setup_then_router_stages_per_repeat(self):
        """Setup, then per repeat (wait for a try,) wait for the retry, the disturbance; the first repeat skips the try
        gate when the setup closes the fingers itself (the gating flaw of trial 1)."""
        for name, (builder, kind, yaw, allowed, parent, what) in fam.FAMILIES.items():
            cube = 2 if name.endswith("_stack") else 1
            closes = any(s["op"] == "close" for s in fam.build(name, 2, 0)[0][0]["script"])
            for level in (1, 2, 3):
                for seed in range(6):
                    stages, params = fam.build(name, level, seed)
                    n = params["repeats"]
                    self.assertEqual(len(stages), 1 + 3 * n - int(closes and n > 0), name)
                    self.assertEqual(stages[0]["driver"], "rules")
                    self.assertEqual(stages[0]["until"].get("cube", 1), cube, name)
                    fires = fam.fire_stages(stages)
                    self.assertEqual(len(fires), n, name)
                    for k, i in enumerate(fires):
                        self.assertEqual(stages[i - 1]["until"]["fingers"], ["open"], name)      # the retry gate right before
                        self.assertTrue(all(s["driver"] == "router" and s["until"]["cube"] == cube for s in stages[1:]), name)
                        self.assertEqual([s["op"] for s in stages[i]["script"]], ["nudge"], name)
                        self.assertEqual(stages[i]["script"][0]["r_cm"], params["repeat_list"][k]["shift_cm"])
                    if n and not closes:
                        self.assertEqual(stages[1]["until"]["fingers"], ["closing", "holding"], name)

    def test_held_out_synthetic_families_are_allowed_nowhere_else(self):
        for f in fam.HELD_OUT_SYNTH:
            self.assertEqual(fam.ALL[f][3], ("heldout_synth",))
            self.assertEqual(fam.ALL[f][1], "two")
        self.assertTrue(all("heldout_synth" not in v[3] for f, v in fam.ALL.items() if v[1] == "single"))

    def test_strong_twist_lies_beyond_the_round_7_twist(self):
        for level in (1, 2, 3):
            for seed in range(5):
                p = fam.build("twist_edge_strong", level, seed)[1]["setup"]
                self.assertGreaterEqual(p["yaw_misalignment_deg"], 28)
                self.assertLessEqual(p["yaw_misalignment_deg"], 40)

    def test_the_shift_ranges_grow_with_the_level(self):
        for table in (fam.PAD_SHIFT, fam.PRE_SHIFT):
            lows, highs = [table[k][0] for k in (1, 2, 3)], [table[k][1] for k in (1, 2, 3)]
            self.assertEqual(lows, sorted(lows))
            self.assertEqual(highs, sorted(highs))

    def test_the_repeat_of_the_fixed_families_never_changes_its_kind(self):
        for name, kind in (("edge_twist_repeat", "pad_nudge"), ("nudge_repeat", "pad_nudge")):
            for seed in range(10):
                self.assertTrue(all(r["kind"] == kind for r in fam.build(name, 2, seed)[1]["repeat_list"]))


class Manifests(unittest.TestCase):
    @unittest.skipUnless(MANIFESTS, "no manifest yet")
    def test_scenes_of_every_split_unique_ids_one_scene_per_family_and_allowed_families(self):
        split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
        dev_episodes = set(split_map)
        for p in MANIFESTS:
            m = json.loads(p.read_text())
            ids = [v["id"] for v in m["rollouts"]]
            self.assertEqual(len(ids), len(set(ids)), p.name)
            scene_of = {}
            for v in m["rollouts"]:
                eps = v["episodes"]
                if v["split"] in ("train", "val", "test"):
                    self.assertTrue(all(split_map[e] == v["split"] for e in eps), v["id"])
                elif v["split"] == "heldout_final":
                    self.assertTrue(all(101 <= e <= 130 for e in eps), v["id"])
                else:
                    self.assertEqual(v["split"], "heldout_synth")
                    self.assertTrue(all(e in (98, 99, 100) for e in eps) and v["layout"]["type"] in ("clutter", "near_stack", "corners"), v["id"])
                self.assertTrue(v["split"] in ("train", "val", "test") or not set(eps) & dev_episodes, v["id"])
                if m["purpose"] == "dataset" and v["family"] in fam.ALL:
                    self.assertIn(v["split"], fam.ALL[v["family"]][3], v["id"])
                scene_of.setdefault(v["family_id"], set()).add(tuple(eps))
            self.assertTrue(all(len(s) == 1 for s in scene_of.values()), p.name)

    @unittest.skipUnless(MANIFESTS, "no manifest yet")
    def test_synthetic_layouts_keep_their_distances(self):
        import math
        for p in MANIFESTS:
            for v in json.loads(p.read_text())["rollouts"]:
                lay = v.get("layout")
                if not lay:
                    continue
                c1, c2, t = lay["cube_1"], lay["cube_2"], lay["target"]
                self.assertTrue(all(math.dist(a, b) >= 0.06 - 1e-6 for a, b in ((c1, c2), (c1, t), (c2, t))), v["id"])
                if lay["type"] == "clutter":
                    self.assertLessEqual(math.dist(c1, c2), 0.085 + 1e-6)
                if lay["type"] == "near_stack":
                    self.assertLessEqual(math.dist(c2, t), 0.09 + 1e-6)

    @unittest.skipUnless(MANIFESTS, "no manifest yet")
    def test_rejected_scenes_are_never_drawn(self):
        """The ban key is the family and the episodes, plus the layout type for a synthetic scene (the same episodes
        with another layout are another scene)."""
        def key(family, episodes, layout_type):
            return (family, tuple(episodes)) + ((layout_type,) if layout_type else ())

        for p in MANIFESTS:
            name = p.stem.removeprefix("manifest_")
            rej = HERE / "manifest" / f"rejected_{name}_all.json"
            if not rej.exists():
                continue
            banned = {key(r["family"], r["episodes"], r.get("layout_type")) for r in json.loads(rej.read_text())}
            m = json.loads(p.read_text())
            drawn = [v["id"] for v in m["rollouts"]
                     if key(v["family"], v["episodes"], (v.get("layout") or {}).get("type")) in banned]
            self.assertFalse(drawn, p.name)

    def test_closed_variants_leave_no_outcome_in_the_generation_logs(self):
        for log in list((HERE / "runs").glob("*/generation.log")) + list((HERE / "runs_dry").glob("*/generation.log")) if (HERE / "runs").exists() else []:
            for line in log.read_text().splitlines():
                if any(f"] {s}-" in line for s in ("test", "heldout_synth", "heldout_final")):
                    self.assertNotIn("windows", line)
                    self.assertNotIn("setup_valid", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
