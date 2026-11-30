"""Known-answer unit tests for every pure function of episode_to_perception.py.

Run from the script folder:  python -m unittest discover -s tests -v
No dataset is needed; all inputs are generated here.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import episode_to_perception as ep  # noqa: E402

T = ep.THRESHOLDS
PI = math.pi
RNG = np.random.default_rng(1234)


def quat_from_yaw(yaw):
    """[w, x, y, z] for a pure rotation about z."""
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


class TestAngles(unittest.TestCase):
    def test_wrap_angle_known_values(self):
        cases = {0: 0, 1: 1, -1: -1, PI: PI, -PI: PI, 3 * PI: PI, 2 * PI: 0, PI + 0.1: -PI + 0.1,
                 -PI - 0.1: PI - 0.1, 7.0: 7.0 - 2 * PI, -7.0: -7.0 + 2 * PI, 100 * PI + 0.5: 0.5}
        for a, want in cases.items():
            self.assertAlmostEqual(ep.wrap_angle(a), want, places=12, msg=f"wrap({a})")

    def test_wrap_angle_range_random(self):
        for a in RNG.uniform(-50, 50, 10_000):
            w = ep.wrap_angle(a)
            self.assertTrue(-PI < w <= PI)
            self.assertAlmostEqual(math.cos(w), math.cos(a), places=10)
            self.assertAlmostEqual(math.sin(w), math.sin(a), places=10)

    def test_wrap_symmetric_known_values(self):
        q = PI / 2
        cases = {0: 0, q: 0, -q: 0, PI: 0, -PI: 0, 3.141: 3.141 - PI, PI / 4: PI / 4, -PI / 4: PI / 4,
                 PI / 4 + 0.01: -PI / 4 + 0.01, 0.3: 0.3, -0.3: -0.3, q + 0.2: 0.2, -q - 0.2: -0.2}
        for a, want in cases.items():
            self.assertAlmostEqual(ep.wrap_symmetric(a), want, places=12, msg=f"wrap_sym({a})")

    def test_wrap_symmetric_range_random(self):
        for a in RNG.uniform(-20, 20, 10_000):
            w = ep.wrap_symmetric(a)
            self.assertTrue(-PI / 4 < w <= PI / 4)
            # Same orientation modulo 90 degrees.
            self.assertAlmostEqual(math.cos(4 * w), math.cos(4 * a), places=9)


class TestQuaternion(unittest.TestCase):
    def test_yaw_from_pure_z_rotation(self):
        for yaw in np.linspace(-PI + 1e-6, PI, 721):
            self.assertAlmostEqual(ep.yaw_from_quat_wxyz(quat_from_yaw(yaw)), yaw, places=9)

    def test_yaw_with_small_tilt(self):
        # yaw about z then a small roll/pitch: yaw must survive within 1e-6 for tilt <= 2 degrees.
        tilt = math.radians(2)
        for yaw in RNG.uniform(-PI, PI, 500):
            qz = quat_from_yaw(yaw)
            qx = [math.cos(tilt / 2), math.sin(tilt / 2), 0, 0]
            got = ep.yaw_from_quat_wxyz(quat_mul(qz, qx))
            self.assertLess(abs(ep.wrap_angle(got - yaw)), 1e-6)

    def test_sign_flip_invariance(self):
        # q and -q are the same rotation.
        for yaw in RNG.uniform(-PI, PI, 200):
            q = quat_from_yaw(yaw)
            self.assertAlmostEqual(ep.yaw_from_quat_wxyz([-v for v in q]), ep.yaw_from_quat_wxyz(q), places=12)

    def test_dataset_like_example(self):
        # Episode 42 step 0: quat [-0.937, 0, 0, 0.35] -> stored yaw -0.715.
        self.assertAlmostEqual(ep.yaw_from_quat_wxyz([-0.937, 0, 0, 0.35]), -0.7153, places=3)


class TestCamera(unittest.TestCase):
    def test_xmat_orthonormal_and_matches_mujoco(self):
        cam = ep.CAMERA_FRONT_PIXELS
        R = np.asarray(cam["xmat_world_from_cam"])
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)
        # Values read back from the compiled MuJoCo model (data.cam_xmat of `front_pixels`).
        np.testing.assert_allclose(R, [[0, -0.628104, 0.778129], [1, 0, 0], [0, 0.778129, 0.628104]], atol=2e-6)
        self.assertAlmostEqual(cam["focal_px"], 112 / math.tan(math.radians(22.5)), places=9)
        self.assertEqual(cam["principal_point"], [112, 112])

    def test_known_projections(self):
        cam = ep.CAMERA_FRONT_PIXELS
        R, p0 = np.asarray(cam["xmat_world_from_cam"]), np.asarray(cam["position_xyz"])
        u, v, d = ep.project_to_pixels([0, 0, 0])            # world origin = robot base, visible top-middle
        self.assertAlmostEqual(u, 115.1, delta=0.15)
        self.assertAlmostEqual(v, 75.6, delta=0.15)
        self.assertAlmostEqual(d, 1.2207, delta=0.002)
        ahead = p0 - R[:, 2]                                 # 1 m along the viewing direction (-z)
        np.testing.assert_allclose(ep.project_to_pixels(ahead), [112, 112, 1.0], atol=1e-9)
        u2, v2, _ = ep.project_to_pixels(ahead + 0.1 * R[:, 0])   # camera +x -> right
        self.assertAlmostEqual(u2 - 112, 0.1 * cam["focal_px"], places=9)
        self.assertAlmostEqual(v2, 112, places=9)
        u3, v3, _ = ep.project_to_pixels(ahead + 0.1 * R[:, 1])   # camera +y -> up (smaller v)
        self.assertAlmostEqual(112 - v3, 0.1 * cam["focal_px"], places=9)
        self.assertAlmostEqual(u3, 112, places=9)
        self.assertIsNone(ep.project_to_pixels(p0 + R[:, 2]))      # behind the camera

    def test_camera_from_xyaxes_identity(self):
        cam = ep.camera_from_xyaxes((0, 0, 0), (1, 0, 0, 0, 1, 0), 90, 100, 100, "id")
        np.testing.assert_allclose(cam["xmat_world_from_cam"], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(cam["focal_px"], 50.0)
        np.testing.assert_allclose(ep.project_to_pixels([0.5, 0.5, -1], cam), [75, 25, 1], atol=1e-9)
        # Non-orthogonal y input is corrected the way MuJoCo does it.
        cam2 = ep.camera_from_xyaxes((0, 0, 0), (1, 0, 0, 0.3, 1, 0), 90, 100, 100, "skew")
        np.testing.assert_allclose(cam2["xmat_world_from_cam"], np.eye(3), atol=1e-12)


class TestRelativePose(unittest.TestCase):
    def test_known_example(self):
        r = ep.relative_pose([1.0, 2.0, 3.0], 0.5, [1.3, 1.6, 3.0], -0.5)
        np.testing.assert_allclose(r["delta_xyz"], [0.3, -0.4, 0.0], atol=1e-12)
        self.assertAlmostEqual(r["distance"], 0.5)
        self.assertAlmostEqual(r["distance_xy"], 0.5)
        self.assertAlmostEqual(r["dz"], 0.0)
        self.assertAlmostEqual(r["yaw_rel"], -1.0)
        self.assertAlmostEqual(r["yaw_rel_sym"], ep.wrap_symmetric(-1.0))
        self.assertAlmostEqual(r["azimuth"], math.atan2(-0.4, 0.3))     # -0.927 rad: toward +x and -y
        self.assertAlmostEqual(r["elevation"], 0.0)
        self.assertEqual(r["direction_xy"], "+x-y")
        self.assertEqual(r["direction_z"], "level")

    def test_random_pairs(self):
        for _ in range(2000):
            a, b = RNG.uniform(-1, 1, 3), RNG.uniform(-1, 1, 3)
            ya, yb = RNG.uniform(-4, 4, 2)
            r = ep.relative_pose(a, ya, b, yb)
            np.testing.assert_allclose(r["delta_xyz"], b - a, atol=1e-12)
            self.assertAlmostEqual(r["distance"], np.linalg.norm(b - a), places=12)
            self.assertAlmostEqual(r["distance_xy"], np.linalg.norm((b - a)[:2]), places=12)
            self.assertAlmostEqual(r["dz"], b[2] - a[2], places=12)
            self.assertAlmostEqual(r["yaw_rel"], ep.wrap_angle(yb - ya), places=12)
            self.assertTrue(-PI / 4 < r["yaw_rel_sym"] <= PI / 4)
            # Direction angles reconstruct the offset.
            self.assertTrue(-PI < r["azimuth"] <= PI and -PI / 2 <= r["elevation"] <= PI / 2)
            self.assertAlmostEqual(math.cos(r["azimuth"]) * r["distance_xy"], b[0] - a[0], places=12)
            self.assertAlmostEqual(math.sin(r["azimuth"]) * r["distance_xy"], b[1] - a[1], places=12)
            self.assertAlmostEqual(math.sin(r["elevation"]) * r["distance"], b[2] - a[2], places=12)
            self.assertEqual(r["direction_xy"], ep.direction_xy_state(b - a))
            self.assertEqual(r["direction_z"], ep.direction_z_state(b[2] - a[2]))
            # delta is antisymmetric, distance symmetric.
            r2 = ep.relative_pose(b, yb, a, ya)
            np.testing.assert_allclose(r2["delta_xyz"], -np.asarray(r["delta_xyz"]), atol=1e-12)
            self.assertAlmostEqual(r2["distance"], r["distance"], places=12)
            self.assertAlmostEqual(r2["yaw_rel"], ep.wrap_angle(-r["yaw_rel"]), places=12)

    def test_no_yaw(self):
        r = ep.relative_pose([0, 0, 0], 0.0, [0, 0, 1], None)
        self.assertNotIn("yaw_rel", r)
        self.assertEqual(r["distance"], 1.0)


class TestStates(unittest.TestCase):
    def check_boundary(self, fn, thr_key, below, at_or_above, *, inclusive_upper=False, args=lambda v: (v,)):
        thr = T[thr_key]
        eps = 1e-9
        self.assertEqual(fn(*args(thr - eps)), below)
        self.assertEqual(fn(*args(thr + eps)), at_or_above)
        self.assertEqual(fn(*args(thr)), below if inclusive_upper else at_or_above)

    def test_gripper_height(self):
        self.check_boundary(ep.gripper_height_state, "gripper_height_at_table", "at_table", "low")
        self.check_boundary(ep.gripper_height_state, "gripper_height_low", "low", "high")
        self.assertEqual(ep.gripper_height_state(0.275), "high")  # starting pose

    def test_block_height(self):
        self.check_boundary(ep.block_height_state, "cube_lifted", "on_table", "lifted")
        self.assertEqual(ep.block_height_state(0.02), "on_table")

    def test_yaw_alignment(self):
        self.check_boundary(ep.yaw_alignment_state, "yaw_aligned", "aligned", "misaligned")
        self.assertEqual(ep.yaw_alignment_state(-0.05), "aligned")
        self.assertEqual(ep.yaw_alignment_state(-0.5), "misaligned")

    def test_cube_rel_gripper(self):
        f = ep.cube_rel_gripper_state
        self.assertEqual(f(0.007, 0.006, -0.004), "in_gripper")       # ep 42 step 65
        self.assertEqual(f(T["rel_in_gripper"], 0.0, -T["rel_in_gripper"]), "above_cube")
        self.assertEqual(f(0.10, 0.01, -0.0995), "above_cube")         # straight above
        self.assertEqual(f(0.10, 0.01, +0.0995), "far")                # cube above the gripper: not "above_cube"
        self.assertEqual(f(0.03, 0.03, 0.0), "near")
        self.assertEqual(f(T["rel_near"], T["rel_near"], 0.0), "far")
        self.assertEqual(f(0.5, 0.4, -0.3), "far")

    def test_target_rel_gripper(self):
        f = ep.target_rel_gripper_state
        self.assertEqual(f(0.3, 0.019), "above_target")
        self.assertEqual(f(0.034, 0.009), "above_target")             # ep 42 step 65
        self.assertEqual(f(0.03, 0.03), "near")
        self.assertEqual(f(0.05, 0.05), "far")

    def test_target_rel_cube(self):
        f = ep.target_rel_cube_state
        self.assertEqual(f(T["at_target"]), "at_target")               # inclusive (matches dataset success)
        self.assertEqual(f(T["at_target"] + 1e-9), "near")
        self.assertEqual(f(T["cube_target_near"]), "far")
        self.assertEqual(f(0.031), "at_target")

    def test_directions(self):
        f = ep.direction_xy_state
        cases = {(1, 0, 0): "+x", (1, 1, 0): "+x+y", (0, 1, 5): "+y", (-1, 1, 0): "-x+y", (-1, 0, 0): "-x",
                 (-1, -1, 0): "-x-y", (0, -1, 0): "-y", (1, -1, 0): "+x-y", (0.005, 0.005, 0.3): "centered", (0, 0, 0): "centered"}
        for d, want in cases.items():
            self.assertEqual(f(d), want, msg=f"direction_xy{d}")
        # Sector boundaries at +/- 22.5 degrees around each direction.
        for deg, want in ((22.4, "+x"), (22.6, "+x+y"), (67.4, "+x+y"), (67.6, "+y"), (-22.4, "+x"), (-22.6, "+x-y"), (179.9, "-x"), (-179.9, "-x")):
            self.assertEqual(f((math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0)), want, msg=f"{deg} deg")
        self.assertEqual(f((T["direction_xy_centered"], 0, 0)), "+x")
        self.assertEqual(f((T["direction_xy_centered"] - 1e-9, 0, 0)), "centered")
        g = ep.direction_z_state
        self.assertEqual(g(0.011), "above")
        self.assertEqual(g(-0.011), "below")
        self.assertEqual(g(0.009), "level")
        self.assertEqual(g(-0.009), "level")
        self.assertEqual(g(T["direction_z_level"]), "above")

    def test_obstacle(self):
        f = ep.obstacle_rel_gripper_state
        self.check_boundary(f, "obstacle_touching", "touching", "near")
        self.check_boundary(f, "obstacle_near", "near", "far")

    def test_gripper_state_table(self):
        v, cc = T["closure_vel_moving"], T["closure_closed"]
        cases = [  # (closure, velocity, contact, nearest block distance) -> state
            ((0.0, 0.0, 0.0, 0.3), "open"), ((cc - 0.01, 0.0, 1.0, 0.01), "open"), ((0.15, 0.0, 0.0, 0.006), "open"),
            ((0.1, v + 0.01, 0.0, 0.01), "closing"), ((0.55, v + 0.01, 1.0, 0.01), "closing"),
            ((0.56, -v - 0.01, 1.0, 0.01), "opening"), ((0.1, -v - 0.01, 0.0, 0.3), "opening"),
            ((0.56, 0.0, 1.0, 0.006), "holding"), ((cc, v, 0.51, 0.019), "holding"), ((0.56, -v, 1.0, 0.0), "holding"),
            ((0.383, 0.0, 1.0, 0.004), "holding"),                                     # diagonal grasp (ep 9084)
            ((0.547, 0.0, 0.1, 0.005), "released"), ((0.56, 0.0, 0.5, 0.01), "released"),  # after placing, squeeze gone
            ((0.56, 0.0, 0.0, 0.02), "closed_empty"), ((0.56, 0.0, 1.0, None), "closed_empty"), ((0.56, 0.0, 0.0, 0.5), "closed_empty"),
            ((0.02, 1.6, 0.0, 0.3), "open"), ((0.04, -2.0, 0.0, 0.006), "open"),              # finger jitter while open
            ((T["closure_jitter"], v + 0.01, 0.0, 0.3), "closing"),
        ]
        for (c, vel, ct, d), want in cases:
            self.assertEqual(ep.gripper_state(c, vel, ct, d), want, msg=f"gripper_state{(c, vel, ct, d)}")

    def test_gripper_state_random_consistency(self):
        for _ in range(5000):
            c, vel, ct, d = RNG.uniform(0, 0.6), RNG.uniform(-3, 3), RNG.uniform(0, 1), RNG.uniform(0, 0.3)
            s = ep.gripper_state(c, vel, ct, d)
            if c < T["closure_jitter"]:
                self.assertEqual(s, "open")
            elif abs(vel) > T["closure_vel_moving"]:
                self.assertEqual(s, "closing" if vel > 0 else "opening")
            elif c < T["closure_closed"]:
                self.assertEqual(s, "open")
            elif d >= T["hold_distance"]:
                self.assertEqual(s, "closed_empty")
            else:
                self.assertEqual(s, "holding" if ct > T["contact_in_contact"] else "released")

    def test_action_state(self):
        f = ep.action_state
        self.assertEqual(f([0, 0, 0.99, 0, 0.35]), {"move": "move_up", "gripper": "close"})    # ep 42 step 119-like
        self.assertEqual(f([0, 0, -0.77, 0, 0.39]), {"move": "move_down", "gripper": "close"})
        self.assertEqual(f([0.6, -0.5, 0.1, 0, -0.5]), {"move": "move_xy", "gripper": "open"})
        self.assertEqual(f([0.1, 0.1, 0.1, 0.9, 0.05]), {"move": "rotate", "gripper": "neutral"})
        self.assertEqual(f([0.1, 0.1, 0.1, 0.1, 0.0]), {"move": "hold_position", "gripper": "neutral"})
        self.assertEqual(f([0.25, 0.25, 0, 0, 0]), {"move": "move_xy", "gripper": "neutral"})  # hypot = 0.354 > 0.3
        self.assertEqual(f([float("nan")] * 5), {"move": "none", "gripper": "none"})
        self.assertEqual(f([0, 0, 0, 0, T["action_gripper"]]), {"move": "hold_position", "gripper": "neutral"})


class TestBuildState(unittest.TestCase):
    def make_row(self, g=(0.4, 0.0, 0.05), gyaw=1.0, blocks=None, target=0, tpos=(0.5, 0.1, 0.02), tyaw=0.2,
                 closure=0.56, vel=0.0, contact=1.0, action=(0, 0, -0.8, 0, 0.4)):
        blocks = blocks or {0: ((0.405, -0.004, 0.047), 1.0 + PI / 2)}
        row = {"proprio_effector_pos": np.array(g), "proprio_effector_yaw": np.array([gyaw]),
               "proprio_gripper_opening": np.array([closure]), "proprio_gripper_vel": np.array([vel]),
               "proprio_gripper_contact": np.array([contact]), "control": np.zeros(7) + [0, 0, 0, 0, 0, 0, 255.0],
               "privileged_target_block": np.int64(target), "privileged_target_block_pos": np.array(tpos),
               "privileged_target_block_yaw": np.array([tyaw]), "action": np.array(action, dtype=np.float32)}
        for k, (pos, yaw) in blocks.items():
            row[f"privileged_block_{k}_pos"] = np.array(pos)
            row[f"privileged_block_{k}_yaw"] = np.array([yaw])
            row[f"privileged_block_{k}_quat"] = np.array(quat_from_yaw(yaw))
        return row

    def test_single_cube_holding(self):
        st = ep.build_state(self.make_row(), [0])
        self.assertEqual(st["gripper"]["state"], "holding")
        self.assertEqual(st["gripper"]["held_block"], 0)
        self.assertEqual(st["gripper"]["command"], 1.0)
        self.assertTrue(st["gripper"]["in_contact"])
        self.assertEqual(st["gripper"]["height_state"], "low")
        self.assertEqual(st["cube"]["state"], "lifted")
        self.assertEqual(st["cube_rel_gripper"]["state"], "in_gripper")
        self.assertEqual(st["cube_rel_gripper"]["yaw_state"], "aligned")   # yaw differs by exactly 90 degrees
        np.testing.assert_allclose(st["cube_rel_gripper"]["delta_xyz"], [0.005, -0.004, -0.003], atol=1e-12)
        np.testing.assert_allclose(st["target_rel_gripper"]["delta_xyz"], [0.1, 0.1, -0.03], atol=1e-12)
        self.assertEqual(st["target_rel_gripper"]["state"], "far")
        self.assertEqual((st["target_rel_gripper"]["direction_xy"], st["target_rel_gripper"]["direction_z"]), ("+x+y", "below"))
        self.assertAlmostEqual(st["target_rel_gripper"]["azimuth"], math.pi / 4)
        self.assertEqual((st["cube_rel_gripper"]["direction_xy"], st["cube_rel_gripper"]["direction_z"]), ("centered", "level"))
        self.assertEqual(st["target_rel_cube"]["state"], "far")
        self.assertFalse(st["target_rel_cube"]["at_target"])
        self.assertEqual(st["obstacles"], [])
        self.assertEqual(st["expert_action"]["move"], "move_down")
        self.assertEqual(st["expert_action"]["gripper"], "close")
        # Traceability: inputs echo the raw row values.
        self.assertEqual(st["cube"]["inputs"]["privileged_block_0_pos"], [0.405, -0.004, 0.047])
        self.assertEqual(st["gripper"]["inputs"]["proprio_gripper_opening"], 0.56)

    def test_multi_cube_obstacles_and_target_index(self):
        blocks = {0: ((0.3, 0.3, 0.02), 0.0), 1: ((0.4, 0.0, 0.02), 0.5), 2: ((0.42, 0.02, 0.02), 0.0)}
        st = ep.build_state(self.make_row(blocks=blocks, target=1, closure=0.0, contact=0.0,
                                          action=(0.5, 0.5, 0, 0, 0)), [0, 1, 2])
        self.assertEqual(st["cube"]["block_id"], 1)
        self.assertEqual([o["block_id"] for o in st["obstacles"]], [0, 2])
        self.assertEqual(st["obstacles"][1]["rel_gripper"]["state"], "near")   # ~3.7 cm away
        self.assertEqual(st["obstacles"][0]["rel_gripper"]["state"], "far")
        self.assertEqual(st["gripper"]["state"], "open")
        self.assertIsNone(st["gripper"]["held_block"])
        self.assertEqual(st["cube_rel_gripper"]["state"], "above_cube")       # 3 cm straight above block 1
        self.assertEqual((st["cube_rel_gripper"]["direction_xy"], st["cube_rel_gripper"]["direction_z"]), ("centered", "below"))
        self.assertAlmostEqual(st["cube_rel_gripper"]["elevation"], -math.pi / 2)
        self.assertEqual(st["expert_action"]["move"], "move_xy")

    def test_released_after_placing(self):
        st = ep.build_state(self.make_row(g=(0.454, -0.068, 0.02), blocks={0: ((0.452, -0.068, 0.02), 1.0)},
                                          tpos=(0.454, -0.068, 0.02), tyaw=1.0, closure=0.547, contact=0.1), [0])
        self.assertEqual(st["gripper"]["state"], "released")
        self.assertIsNone(st["gripper"]["held_block"])
        self.assertFalse(st["gripper"]["in_contact"])
        self.assertEqual(st["cube"]["state"], "on_table")
        self.assertEqual(st["target_rel_cube"]["state"], "at_target")
        self.assertTrue(st["target_rel_cube"]["at_target"])
        self.assertEqual(st["target_rel_cube"]["yaw_state"], "aligned")

    def test_holding_an_obstacle_is_reported(self):
        blocks = {0: ((0.3, 0.3, 0.02), 0.0), 1: ((0.405, -0.004, 0.047), 0.0)}
        st = ep.build_state(self.make_row(blocks=blocks, target=0), [0, 1])
        self.assertEqual(st["gripper"]["state"], "holding")
        self.assertEqual(st["gripper"]["held_block"], 1)
        self.assertEqual(st["obstacles"][0]["rel_gripper"]["state"], "touching")

    def test_json_serializable_and_nan_action(self):
        import json
        st = ep.build_state(self.make_row(action=(float("nan"),) * 5), [0])
        json.dumps(st)  # must not raise
        self.assertEqual(st["expert_action"]["values"], [None] * 5)
        self.assertEqual(st["expert_action"]["move"], "none")

    def test_discover_blocks(self):
        names = ["privileged_block_0_pos", "privileged_block_12_pos", "privileged_block_3_quat", "privileged_target_block_pos", "qpos"]
        self.assertEqual(ep.discover_blocks(names), [0, 12])


if __name__ == "__main__":
    unittest.main()
