"""Cross-checks of episode_to_perception.py against the real dataset.

Skipped when the dataset is not available. The dataset path is taken from
$PERCEPTION_TEST_DATASET, else $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5.
Episodes checked: a fixed spread over the file plus 10 seeded random ones.

Run from the script folder:  python -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import episode_to_perception as ep  # noqa: E402

T = ep.THRESHOLDS
DATASET = Path(os.environ.get("PERCEPTION_TEST_DATASET")
               or Path(os.environ.get("STABLEWM_HOME", "")) / "datasets" / "ogbench" / "cube_single_expert.h5")
FIXED_EPISODES = [0, 1, 42, 999, 2500, 5000, 7777, 9999]
N_RANDOM = 10


def load_episode(f, e):
    off, ln = int(f["ep_offset"][e]), int(f["ep_len"][e])
    r = slice(off, off + ln)
    skip = {"pixels", "ep_len", "ep_offset"}
    n = f["ep_idx"].shape[0]
    return {k: f[k][r] for k in f.keys() if k not in skip and f[k].shape[0] == n}


@unittest.skipUnless(DATASET.is_file(), f"dataset not found: {DATASET}")
class TestAgainstDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import h5py
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
        cls.f = h5py.File(DATASET, "r")
        n_eps = cls.f["ep_len"].shape[0]
        rng = np.random.default_rng(2024)
        extra = rng.choice(n_eps, size=N_RANDOM, replace=False).tolist()
        cls.episodes = sorted(set(e for e in FIXED_EPISODES if e < n_eps) | set(extra))
        cls.data = {e: load_episode(cls.f, e) for e in cls.episodes}
        cls.block_ids = ep.discover_blocks(list(cls.f.keys()))
        # Build every state once; reused by the tests below.
        cls.states = {}
        for e, d in cls.data.items():
            cls.states[e] = [ep.build_state({k: v[i] for k, v in d.items()}, cls.block_ids) for i in range(len(d["ep_idx"]))]

    @classmethod
    def tearDownClass(cls):
        cls.f.close()

    def all_states(self):
        for e, sts in self.states.items():
            for i, st in enumerate(sts):
                yield e, i, st

    # ---- conventions -----------------------------------------------------
    def test_quaternion_order_matches_stored_yaw(self):
        for e, d in self.data.items():
            for k in self.block_ids:
                for q, y in zip(d[f"privileged_block_{k}_quat"], d[f"privileged_block_{k}_yaw"][:, 0]):
                    self.assertLess(abs(ep.wrap_angle(ep.yaw_from_quat_wxyz(q) - y)), 2e-3, msg=f"ep {e} block {k}")

    def test_gripper_points_down(self):
        for e, d in self.data.items():
            jp = d["proprio_joint_pos"]
            self.assertLess(np.abs(jp[:, 4] + math.pi / 2).max(), 0.03, msg=f"ep {e}: wrist-2 not at -pi/2")
            self.assertLess(np.abs(jp[:, 1] + jp[:, 2] + jp[:, 3] + math.pi / 2).max(), 0.12, msg=f"ep {e}: tool pitch")

    def test_effector_yaw_consistent_with_observation(self):
        for e, d in self.data.items():
            y = d["proprio_effector_yaw"][:, 0]
            np.testing.assert_allclose(np.cos(y), d["observation"][:, 15], atol=1e-6, err_msg=f"ep {e}")
            np.testing.assert_allclose(np.sin(y), d["observation"][:, 16], atol=1e-6, err_msg=f"ep {e}")

    # ---- per-section maths ------------------------------------------------
    def test_gripper_section_echoes_raw_fields(self):
        for e, i, st in self.all_states():
            d = self.data[e]
            g = st["gripper"]
            np.testing.assert_array_equal(g["position_xyz"], d["proprio_effector_pos"][i])
            self.assertEqual(g["yaw"], float(d["proprio_effector_yaw"][i, 0]))
            self.assertEqual(g["closure"], float(d["proprio_gripper_opening"][i, 0]))
            self.assertEqual(g["command"], float(d["control"][i, -1]) / 255.0)
            self.assertEqual(g["in_contact"], bool(d["proprio_gripper_contact"][i, 0] > T["contact_in_contact"]))

    def test_relative_vectors_reconstruct_positions(self):
        for e, i, st in self.all_states():
            g = np.asarray(st["gripper"]["position_xyz"])
            np.testing.assert_allclose(g + st["cube_rel_gripper"]["delta_xyz"], st["cube"]["position_xyz"], atol=1e-12)
            np.testing.assert_allclose(g + st["target_rel_gripper"]["delta_xyz"], st["target"]["position_xyz"], atol=1e-12)
            np.testing.assert_allclose(np.asarray(st["cube"]["position_xyz"]) + st["target_rel_cube"]["delta_xyz"],
                                       st["target"]["position_xyz"], atol=1e-12)
            for key in ("cube_rel_gripper", "target_rel_gripper", "target_rel_cube"):
                r = st[key]
                self.assertAlmostEqual(r["distance"], float(np.linalg.norm(r["delta_xyz"])), places=12)
                self.assertAlmostEqual(r["distance_xy"], float(np.linalg.norm(r["delta_xyz"][:2])), places=12)
                self.assertEqual(r["dz"], r["delta_xyz"][2])

    def test_yaw_relations(self):
        for e, i, st in self.all_states():
            g, c, t = st["gripper"]["yaw"], st["cube"]["yaw"], st["target"]["yaw"]
            self.assertAlmostEqual(st["cube_rel_gripper"]["yaw_rel"], ep.wrap_angle(c - g), places=12)
            self.assertAlmostEqual(st["target_rel_gripper"]["yaw_rel"], ep.wrap_angle(t - g), places=12)
            self.assertAlmostEqual(st["target_rel_cube"]["yaw_rel"], ep.wrap_angle(t - c), places=12)
            for key in ("cube_rel_gripper", "target_rel_gripper", "target_rel_cube"):
                self.assertAlmostEqual(st[key]["yaw_rel_sym"], ep.wrap_symmetric(st[key]["yaw_rel"]), places=12)

    def test_direction_fields_consistent(self):
        above = above_below = 0
        for e, i, st in self.all_states():
            for key in ("cube_rel_gripper", "target_rel_gripper", "target_rel_cube"):
                r = st[key]
                dx, dy, dz = r["delta_xyz"]
                want_az = ep.wrap_angle(math.atan2(dy, dx)) if r["distance_xy"] > 0 else 0.0
                self.assertAlmostEqual(r["azimuth"], want_az, places=12)
                self.assertAlmostEqual(r["elevation"], math.atan2(dz, r["distance_xy"]), places=12)
                self.assertEqual(r["direction_xy"], ep.direction_xy_state(r["delta_xyz"]))
                self.assertEqual(r["direction_z"], "level" if abs(dz) < T["direction_z_level"] else ("above" if dz > 0 else "below"))
                if r["direction_xy"] != "centered":
                    self.assertGreaterEqual(r["distance_xy"], T["direction_xy_centered"])
            if st["cube_rel_gripper"]["state"] == "above_cube":
                above += 1
                above_below += st["cube_rel_gripper"]["direction_z"] == "below"
        self.assertGreater(above, 0)
        self.assertGreater(above_below / above, 0.95, msg="gripper above the cube but cube not 'below'")

    # ---- physical plausibility of the derived states --------------------
    def test_at_target_matches_dataset_success(self):
        agree = total = 0
        for e, i, st in self.all_states():
            total += 1
            agree += st["target_rel_cube"]["at_target"] == bool(self.data[e]["success"][i])
        self.assertGreater(agree / total, 0.999, msg=f"at_target vs success agreement {agree / total:.4f}")

    def test_holding_consistency_and_lifted_implies_holding(self):
        hold = lifted = lifted_hold = 0
        for e, i, st in self.all_states():
            if st["gripper"]["state"] == "holding":
                hold += 1
                self.assertTrue(st["gripper"]["in_contact"])
                self.assertEqual(st["gripper"]["held_block"], st["cube"]["block_id"])
                self.assertEqual(st["cube_rel_gripper"]["state"], "in_gripper")
            else:
                self.assertIsNone(st["gripper"]["held_block"])
            if st["cube"]["state"] == "lifted":
                lifted += 1
                lifted_hold += st["gripper"]["state"] == "holding"
        self.assertGreater(hold, 0)
        # Only transient re-grips (|closure velocity| > threshold) or contact flicker may break this.
        self.assertGreater(lifted_hold / lifted, 0.995, msg=f"lifted but not holding: {1 - lifted_hold / lifted:.4f}")

    def test_released_only_after_placing(self):
        released = after = 0
        for e, sts in self.states.items():
            for i, st in enumerate(sts):
                if st["gripper"]["state"] == "released":
                    released += 1
                    after += bool(self.data[e]["success"][max(0, i - 50):i + 1].any())
                    self.assertEqual(st["cube"]["state"], "on_table", msg=f"ep {e} step {i}")
        self.assertGreater(released, 0)
        self.assertGreater(after / released, 0.99, msg="released state outside the release phase")

    def test_cube_yaw_aligned_with_gripper_while_holding(self):
        aligned = hold = 0
        for e, i, st in self.all_states():
            if st["gripper"]["state"] == "holding":
                hold += 1
                aligned += st["cube_rel_gripper"]["yaw_state"] == "aligned"
        self.assertGreater(aligned / hold, 0.95)

    def test_gripper_opens_and_closes_in_order(self):
        # Every episode must show open -> closing -> holding at least once, in that order.
        for e, sts in self.states.items():
            seq = [s["gripper"]["state"] for s in sts]
            i_close = next((i for i, s in enumerate(seq) if s == "closing"), None)
            i_hold = next((i for i, s in enumerate(seq) if s == "holding"), None)
            self.assertIsNotNone(i_close, msg=f"ep {e}: never closing")
            self.assertIsNotNone(i_hold, msg=f"ep {e}: never holding")
            self.assertLess(i_close, i_hold, msg=f"ep {e}: holding before closing")
            self.assertEqual(seq[0], "open", msg=f"ep {e}: does not start open")

    def test_state_vocabulary_coverage(self):
        seen = {k: set() for k in ("gripper.state", "gripper.height_state", "cube.state", "cube_rel_gripper.state",
                                   "target_rel_gripper.state", "target_rel_cube.state", "expert_action.move",
                                   "expert_action.gripper")}
        for e, i, st in self.all_states():
            for key in seen:
                a, b = key.split(".")
                seen[key].add(st[a][b])
        self.assertEqual(seen["gripper.state"], {"open", "closing", "holding", "released", "opening"})  # closed_empty never occurs here
        self.assertEqual(seen["gripper.height_state"], {"at_table", "low", "high"})
        self.assertEqual(seen["cube.state"], {"on_table", "lifted"})
        self.assertEqual(seen["cube_rel_gripper.state"], {"in_gripper", "above_cube", "near", "far"})
        self.assertEqual(seen["target_rel_gripper.state"], {"above_target", "near", "far"})
        self.assertEqual(seen["target_rel_cube.state"], {"at_target", "near", "far"})
        self.assertTrue({"move_xy", "move_up", "move_down", "none"} <= seen["expert_action.move"])
        self.assertTrue({"close", "open", "none"} <= seen["expert_action.gripper"])

    def test_expert_action_matches_motion(self):
        # action[0:3] is a world-frame displacement: correlation with the next-step effector motion.
        for e, d in self.data.items():
            a = d["action"][:-1]; dp = np.diff(d["proprio_effector_pos"], axis=0)
            for i in range(3):
                self.assertGreater(np.corrcoef(a[:, i], dp[:, i])[0, 1], 0.6, msg=f"ep {e} action[{i}]")
        for e, i, st in self.all_states():
            if i == len(self.states[e]) - 1:
                self.assertEqual(st["expert_action"]["move"], "none")  # NaN action on the last step

    def test_projected_cube_centre_hits_red_cube(self):
        # One clean frame per episode (cube on the table, gripper > 10 cm away): the projected cube
        # centre must land on the red blob of the stored frame.
        errors = []
        for e, d in self.data.items():
            dist = np.linalg.norm(d["privileged_block_0_pos"] - d["proprio_effector_pos"], axis=1)
            cand = np.flatnonzero((dist > 0.10) & (d["privileged_block_0_pos"][:, 2] < 0.03))
            if cand.size == 0:
                continue
            i = int(cand[0])
            img = self.f["pixels"][int(self.f["ep_offset"][e]) + i].astype(int)
            mask = (img[..., 0] > 90) & (img[..., 0] > 2 * img[..., 1]) & (img[..., 0] > 2 * img[..., 2])
            if mask.sum() < 20:
                continue
            ys, xs = np.nonzero(mask)
            u, v, _ = ep.project_to_pixels(d["privileged_block_0_pos"][i])
            errors.append(math.hypot(u - xs.mean(), v - ys.mean()))
        self.assertGreaterEqual(len(errors), 5)
        self.assertLess(float(np.median(errors)), 3.0, msg=f"median projection error {np.median(errors):.2f} px")
        self.assertLess(max(errors), 8.0, msg=f"max projection error {max(errors):.2f} px")

    def test_last_step_flags(self):
        for e, d in self.data.items():
            self.assertTrue(bool(d["truncated"][-1]))
            self.assertTrue(np.isnan(d["reward"][0]))


if __name__ == "__main__":
    unittest.main()
