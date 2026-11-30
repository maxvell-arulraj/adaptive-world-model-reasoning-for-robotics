"""Focused checks of rounds 3 and 4 (standard unittest; the experiment venv).

    .venv/bin/python 4.training-round-3/checks/run_checks.py                      (fast checks: no dataset needed)
    .venv/bin/python 4.training-round-3/checks/run_checks.py --dataset 4.training-round-3/dataset_v3.npz --manifest v3 \\
        --runs <round 3 run> <round 4 run>                                        (also the data-dependent checks)

Checks: fractional movement parsing and schema compatibility; label semantics (harmless short steps, a retry that
recovers, repeated failures, a commanded release, masking at injections and at short windows); episode and scene split
isolation of the manifest and of the dataset; history ordering, boundaries and padding; exclusion of future observations
from the inputs; stable-success detection; checkpoint reload and offline/online prediction consistency of both rounds.
"""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R3 = HERE.parent
NET_DIR = R3.parent
sys.path.insert(0, str(R3))
sys.path.insert(0, str(NET_DIR))
import confidence_net as cn  # noqa: E402
import history_net as hn  # noqa: E402
import labels_v3 as lv  # noqa: E402

OPTIONS: dict = {"dataset": None, "manifest": None, "runs": []}


def fake_state(dx=0.0, dy=0.0, dz=-0.2, gz=0.25, cube_z=0.02, held=False, closure=0.0, at_target=False, tx=0.1, ty=0.1, on_table=True, yaw=0.1):
    """A minimal perception dict (single cube) with the fields the features and the labels read."""
    tz = cube_z - gz
    return {"gripper": {"position_xyz": [0.4, 0.0, gz], "closure": closure, "closure_velocity": 0.0, "command": 0.0, "contact_raw": 1.0 if held else 0.0,
                        "height_state": "high" if gz >= 0.10 else "low", "held_block": 0 if held else None, "state": "holding" if held else "open"},
            "cube": {"position_xyz": [0.4 + dx, dy, cube_z], "state": "on_table" if on_table else "lifted"},
            "cube_rel_gripper": {"delta_xyz": [dx, dy, dz], "distance_xy": float(np.hypot(dx, dy)), "dz": dz, "distance": float(np.sqrt(dx * dx + dy * dy + dz * dz)),
                                 "yaw_rel_sym": yaw, "state": "far"},
            "target": {"position_xyz": [0.4 + tx, ty, 0.02]},
            "target_rel_gripper": {"delta_xyz": [tx, ty, tz], "distance_xy": float(np.hypot(tx, ty)), "state": "above_target" if np.hypot(tx, ty) < 0.02 else "far"},
            "target_rel_cube": {"delta_xyz": [tx - dx, ty - dy, 0.0], "distance": float(np.hypot(tx - dx, ty - dy)), "at_target": at_target}}


def proposal(choice="move above the cube", p=0.9, axes="XY", steps=("2 cm", "0.5 cm")):
    probs = {a: 0.0 for a in cn.ACTIONS}
    probs[choice] = p
    m = {"axes": {"choice": axes, "probabilities": {"X": 0.1, "Y": 0.1, "XY": 0.8}},
         "sign_X": {"choice": "+X", "probabilities": {"+X": 0.9, "-X": 0.1}}, "step_X": {"choice": steps[0], "probabilities": {"0.5 cm": 0.3, "2 cm": 0.7}},
         "sign_Y": {"choice": "-Y", "probabilities": {"+Y": 0.2, "-Y": 0.8}}, "step_Y": {"choice": steps[1], "probabilities": {"0.5 cm": 0.6, "2 cm": 0.4}}}
    return {"choice": choice, "p": p, "probabilities": probs}, m


class ParsingAndSchema(unittest.TestCase):
    def test_fractional_steps(self):
        self.assertEqual(cn.parse_step_cm("0.5 cm"), 0.5)
        self.assertEqual(cn.parse_step_cm("2 cm"), 2.0)
        lab = cn.labels_from_score(True, {"axes": True, "signs": [True], "steps": [{"axis": "X", "remaining": 1.5, "expected": 0.5, "got": "0.5 cm", "ok": True}]})
        self.assertEqual((lab["flag"], lab["short"], lab["overshoot"]), (0, 0, 0))
        lab = cn.labels_from_score(True, {"axes": True, "signs": [True], "steps": [{"axis": "X", "remaining": 0.5, "expected": 0.5, "got": "2 cm", "ok": False}]})
        self.assertEqual((lab["flag"], lab["overshoot"]), (1, 1))
        lab = cn.labels_from_score(True, {"axes": True, "signs": [True], "steps": [{"axis": "X", "remaining": 6, "expected": 2, "got": "0.5 cm", "ok": False}]})
        self.assertEqual((lab["flag"], lab["short"], lab["any_wrong"]), (0, 1, 1))   # a shorter valid step is not a flag

    def test_schema_sizes_and_mismatch(self):
        v1, v3 = cn.SCHEMAS["v1"], cn.SCHEMAS["v3"]
        self.assertEqual((v1.n, v1.n_state), (77, 28))
        self.assertEqual((v3.n, v3.n_state), (71, 31))
        self.assertEqual(cn.FEATURE_NAMES, v1.names)
        na, m = proposal()
        x3 = cn.build_features(fake_state(), "open", na, m, "v3")
        self.assertEqual(x3.shape, (71,))
        self.assertAlmostEqual(float(x3[v3.names.index("move_step_Y_cm")]), 0.5)
        self.assertAlmostEqual(float(x3[v3.names.index("move_p_step_Y_0.5cm")]), 0.6)
        x1 = cn.build_features(fake_state(), "open", na, m, "v1")
        self.assertEqual(x1.shape, (77,))
        self.assertAlmostEqual(float(x1[v1.names.index("move_p_step_Y_1cm")]), 0.0)   # the old option was never asked
        with self.assertRaises(cn.SchemaMismatch):
            cn.check_schema("v1", "v3", "test")
        with self.assertRaises(cn.SchemaMismatch):
            cn.get_schema("v9")
        s = cn.Scaler.fit(np.random.default_rng(0).normal(size=(50, 71)).astype(np.float32), "v3")
        p = HERE / "_scaler_tmp.json"
        s.save(p)
        with self.assertRaises(cn.SchemaMismatch):
            cn.Scaler.load(p, "v1")
        p.unlink()


def rollout_from(seq: list[dict], stop: str = "finished", stable: bool = True, driver: str = "router") -> dict:
    """A synthetic rollout: each item gives the measures of one step and the source of its executed action."""
    states = []
    for i, it in enumerate(seq):
        st = fake_state(**it.get("state", {}))
        e = {"step": i, **st, "router": {"fingers": it.get("fingers", "open"), "phase": "x", "next_action": {"choice": "move above the cube", "p": 0.9}},
             "labels": {"flag": it.get("flag", 0), "na_wrong": 0, "axes_wrong": 0, "sign_wrong": 0, "overshoot": 0, "short": it.get("short", 0), "any_wrong": it.get("flag", 0)}}
        if "source" in it:
            e["action"] = {"values": it.get("action", [0, 0, 0, 0, -0.3]), "source": it["source"]}
        else:
            e["labels"] = None   # terminal entry
        states.append(e)
    return {"id": "t", "driver": driver, "states": states, "summary": {"stop_reason": stop, "stable_success": stable, "injections_actual": []}, "scene": "single", "spec": {}}


class LabelSemantics(unittest.TestCase):
    def test_short_valid_moves_acceptable(self):
        seq = [{"state": {"dx": 0.10 - 0.005 * i}, "source": "router", "short": 1} for i in range(10)] + [{"state": {"dx": 0.05}}]
        decs, meta = lv.label_rollout(rollout_from(seq), lv.Params(horizon=4))
        self.assertTrue(all(d.outcome == 0 for d in decs[:6]), [d.reason for d in decs])
        self.assertEqual(meta["outcome_class"], "completed_stable")

    def test_retry_recovers_and_persistent_failure(self):
        base = {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gz": 0.02}
        between = {"state": base, "source": "router", "action": [0, 0, 0, 0, 1.0]}
        held = {"state": {**base, "held": True, "closure": 0.5}, "fingers": "holding", "source": "router"}
        lifted = {"state": {**base, "held": True, "closure": 0.5, "gz": 0.05, "cube_z": 0.05}, "fingers": "holding", "source": "router"}
        # a failed close (6 steps between), then a successful one within the horizon
        seq = [between] * 6 + [held] * 2 + [lifted] * 3 + [{"state": {**base, "held": True, "closure": 0.5, "gz": 0.06, "cube_z": 0.06}}]
        decs, _ = lv.label_rollout(rollout_from(seq), lv.Params(horizon=8))
        self.assertTrue(all(d.outcome == 0 and d.mask == 0 for d in decs[:6]), [(d.outcome, d.reason) for d in decs])
        # repeated closes without a hold for longer than the horizon: positives, then a stall
        seq = [between] * 20 + [{"state": base}]
        decs, meta = lv.label_rollout(rollout_from(seq, stop="stalled", stable=False), lv.Params(horizon=8, min_terminal=4))
        self.assertTrue(all(d.outcome == 1 for d in decs[:12]), [(d.outcome, d.reason) for d in decs])
        self.assertEqual(decs[0].reason, "no_progress_horizon")
        self.assertEqual(decs[14].reason, "no_progress_to_terminal:stalled")
        self.assertTrue(decs[-1].mask and decs[-1].reason.startswith("short_window_terminal"))
        self.assertEqual(meta["outcome_class"], "stalled")

    def test_release_while_carrying_and_slip_not_blamed(self):
        carry = {"state": {"held": True, "closure": 0.5, "gz": 0.12, "cube_z": 0.12, "dz": 0.0, "tx": 0.1}, "fingers": "holding", "source": "router", "action": [0, 1, 0, 0, 1.0]}
        release = {**carry, "action": [0, 0, 0, 0, -1.0]}
        dropped = {"state": {"held": False, "closure": 0.1, "gz": 0.12, "cube_z": 0.02, "dz": -0.10, "tx": 0.1}, "source": "router"}
        seq = [carry] * 3 + [release] + [dropped] * 6 + [{"state": {"gz": 0.12, "dz": -0.10}}]
        decs, _ = lv.label_rollout(rollout_from(seq, stop="stalled", stable=False), lv.Params(horizon=4, min_terminal=2))
        self.assertEqual((decs[3].outcome, decs[3].reason), (1, "release_while_carrying"))
        # the same loss under a carry command is a slip: the window decides, and here the window is cut short
        seq = [carry] * 3 + [carry] + [dropped] * 2 + [{"state": {"gz": 0.12, "dz": -0.10}}]
        decs, _ = lv.label_rollout(rollout_from(seq, stop="step_cap", stable=False), lv.Params(horizon=8, min_terminal=6))
        self.assertNotEqual(decs[3].reason, "release_while_carrying")
        self.assertTrue(decs[3].mask)

    def test_masking_at_injection_and_rules(self):
        move = {"state": {"dx": 0.10}, "source": "router"}
        inj = {"state": {"dx": 0.10}, "source": "injection:drop"}
        seq = [move] * 3 + [inj] * 3 + [move] * 2 + [{"state": {"dx": 0.10}}]
        decs, _ = lv.label_rollout(rollout_from(seq, stop="step_cap", stable=False), lv.Params(horizon=8, min_terminal=6))
        self.assertTrue(decs[0].mask and decs[0].reason.startswith("short_window_interrupted:injection"))
        self.assertTrue(decs[3].mask and decs[3].reason.startswith("not_router_executed:injection"))
        rules = {"state": {"dx": 0.10 - 0.01}, "source": "rules"}
        seq = [rules] * 5 + [{"state": {"dx": 0.05}}]
        decs, _ = lv.label_rollout(rollout_from(seq, driver="rules"), lv.Params(horizon=3))
        self.assertTrue(all(d.mask and d.reason.startswith("not_router_executed") for d in decs))
        self.assertTrue(all(d.outcome_rules in (0, 1, -1) for d in decs))

    def test_oscillation_same_label_on_both_halves(self):
        # a near-target loop: lower (stage 5) then lift (stage 3) with no net progress; spec v3.1 labels both halves 1,
        # the decision reference of v3.0 called every lift a stage advance (0)
        above = {"state": {"held": True, "closure": 0.5, "gz": 0.09, "cube_z": 0.09, "tx": 0.0, "ty": 0.0}, "fingers": "holding", "source": "router", "action": [0, 0, -1, 0, 1.0]}
        low = {"state": {"held": True, "closure": 0.5, "gz": 0.08, "cube_z": 0.08, "tx": 0.025, "ty": 0.0}, "fingers": "holding", "source": "router", "action": [0, 0, 1, 0, 1.0]}
        seq = [above, low] * 12 + [{"state": {"held": True, "closure": 0.5, "gz": 0.09, "cube_z": 0.09, "tx": 0.0, "ty": 0.0}}]
        run = rollout_from(seq, stop="stalled", stable=False)
        decs, _ = lv.label_rollout(run, lv.Params(horizon=8, min_terminal=4))
        self.assertTrue(all(d.outcome == 1 and d.mask == 0 for d in decs[:14]), [(d.outcome, d.reason) for d in decs])
        decs, _ = lv.label_rollout(run, lv.Params(horizon=8, min_terminal=4, progress_reference="decision"))
        self.assertEqual([d.outcome for d in decs[:6]], [1, 0, 1, 0, 1, 0], [(d.outcome, d.reason) for d in decs])

    def test_stable_step_cap_is_no_failure_evidence(self):
        between = {"state": {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gz": 0.02}, "source": "router", "action": [0, 0, 0, 0, 1.0]}
        seq = [between] * 12 + [{"state": {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gz": 0.02}}]
        decs, meta = lv.label_rollout(rollout_from(seq, stop="step_cap", stable=True), lv.Params(horizon=8, min_terminal=4))
        self.assertEqual((decs[0].outcome, decs[0].reason), (1, "no_progress_horizon"))
        self.assertTrue(all(d.mask and d.reason == "short_window_end:step_cap_stable" for d in decs[5:]), [(d.outcome, d.reason) for d in decs])
        self.assertEqual((meta["outcome_class"], meta["stable_success"]), ("step_cap_stable", True))
        decs, meta = lv.label_rollout(rollout_from(seq, stop="step_cap", stable=False), lv.Params(horizon=8, min_terminal=4))
        self.assertEqual((decs[5].outcome, decs[5].reason, meta["outcome_class"]), (1, "no_progress_to_terminal:step_cap", "step_cap"))

    def test_stage_order(self):
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(dx=0.1), "router": {}})), 0)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(dx=0.005, dz=-0.05)})), 1)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(dx=0.005, dz=0.0, gz=0.02)})), 2)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(held=True, closure=0.5, gz=0.05)})), 3)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(held=True, closure=0.5, gz=0.12)})), 4)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(held=True, closure=0.5, gz=0.12, tx=0.0, ty=0.0)})), 5)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(held=True, closure=0.5, gz=0.02, at_target=True)})), 6)
        self.assertEqual(lv.stage_of(lv.measures({**fake_state(closure=0.05, gz=0.08, at_target=True, dz=-0.06)})), 7)


class HistoryWindows(unittest.TestCase):
    def test_window_order_boundaries_padding(self):
        seq = np.arange(10 * 3, dtype=np.float32).reshape(10, 3)
        w, n = hn.window_of(seq, 0, 4)
        self.assertEqual(n, 0)
        self.assertTrue((w == 0).all())
        w, n = hn.window_of(seq, 2, 4)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(w[:2], seq[0:2])
        self.assertTrue((w[2:] == 0).all())
        w, n = hn.window_of(seq, 9, 4)
        self.assertEqual(n, 4)
        np.testing.assert_array_equal(w, seq[5:9])          # the items before the decision, never the decision's own step
        buf = hn.HistoryBuffer(4, 3)
        for i in range(9):
            buf.update(seq[i, :2], seq[i, 2:])
        w2, n2 = buf.window()
        np.testing.assert_array_equal(w2, w)
        self.assertEqual(n2, 4)
        buf.reset()
        self.assertEqual(buf.window()[1], 0)

    def test_memory_ignores_padding(self):
        import torch

        torch.manual_seed(0)
        net = hn.HistoryGRUNet(5, 3, gru_hidden=4)
        net.eval()
        h = torch.zeros(2, 6, 3)
        h[0, :2] = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        h[1, :2] = h[0, :2]
        h[1, 2:] = 99.0                                     # padding content must not matter when the length says so
        with torch.no_grad():
            m = net.memory(h, torch.tensor([2, 2]))
        self.assertTrue(torch.allclose(m[0], m[1]))
        with torch.no_grad():
            m0 = net.memory(torch.zeros(1, 6, 3), torch.tensor([0]))
        self.assertTrue((m0 == 0).all())


class ManifestIsolation(unittest.TestCase):
    def test_manifest_pools(self):
        if not OPTIONS["manifest"]:
            self.skipTest("no --manifest")
        m = json.loads(Path(OPTIONS["manifest"]).read_text())
        pools = {k: set(v) for k, v in m["pools"].items()}
        for a in pools:
            for b in pools:
                if a != b:
                    self.assertFalse(pools[a] & pools[b], (a, b))
        for r in m["rollouts"]:
            self.assertTrue(all(e in pools[r["split"]] for e in r["episodes"]), r)
            self.assertFalse(set(r["episodes"]) & set(m["closed_loop_episodes"]), r)
        ids = [r["id"] for r in m["rollouts"]]
        self.assertEqual(len(ids), len(set(ids)))


class DatasetChecks(unittest.TestCase):
    def setUp(self):
        if not OPTIONS["dataset"]:
            self.skipTest("no --dataset")
        sys.path.insert(0, str(R3))
        from train_r3 import load_dataset_v3

        self.data = load_dataset_v3(Path(OPTIONS["dataset"]))

    def test_split_isolation(self):
        d = self.data
        ep_split: dict[int, set] = {}
        for e, s in zip(d["episodes"], d["split"]):
            for x in e.split("-"):
                ep_split.setdefault(int(x), set()).add(str(s))
        crossing = {e: s for e, s in ep_split.items() if len(s) > 1}
        self.assertEqual(crossing, {}, f"episodes in several splits: {crossing}")
        r_split = {}
        for r, s in zip(d["rollout"], d["split"]):
            r_split.setdefault(r, set()).add(str(s))
        self.assertTrue(all(len(s) == 1 for s in r_split.values()))

    def test_masked_rows_are_uncertain(self):
        d = self.data
        masked = d["outcome_mask"] == 0
        reasons = set(r.split(":")[0] for r in d["outcome_reason"][masked])
        allowed = {"not_router_executed", "empty_window", "short_window_interrupted", "short_window_terminal", "short_window_end", "unstable_completion", "short_window_horizon"}
        self.assertTrue(reasons <= allowed, reasons - allowed)
        usable = set(r.split(":")[0] for r in d["outcome_reason"][~masked])
        self.assertFalse(usable & {"not_router_executed", "empty_window"}, usable)
        # every positive row on a usable window was executed by the router
        self.assertTrue(all(d["executed_by"][(~masked) & (d["outcome"] == 1)] == "router"))

    def test_history_never_reaches_the_future(self):
        from train_r3 import history_items, windows

        d = self.data
        items = history_items(d)
        rows = np.random.default_rng(0).choice(d["n"], size=min(200, d["n"]), replace=False)
        win, lengths = windows(d, items, rows, 16)
        for k, r in enumerate(rows):
            idx, si = int(d["index"][r]), int(d["seq_index"][r])
            self.assertEqual(int(lengths[k]), min(16, idx))
            off = int(d["seq_offset"][si])
            if lengths[k] > 0:
                np.testing.assert_array_equal(win[k, lengths[k] - 1], items[off + idx - 1])   # the last item is the previous step
            self.assertTrue((win[k, lengths[k]:] == 0).all())
            # the observation of the decision step itself equals the state block of the row's features
            np.testing.assert_allclose(items[off + idx][: cn.SCHEMAS["v3"].n_state], d["X"][r][: cn.SCHEMAS["v3"].n_state], atol=1e-6)

    def test_stable_success_rows(self):
        d = self.data
        for cls in set(d["outcome_class"]):
            rows = d["outcome_class"] == cls
            if cls in ("completed_stable", "step_cap_stable", "stalled_stable"):
                self.assertTrue(all(d["stable_success"][rows] == 1))
            elif cls in ("completed_unstable", "step_cap", "stalled"):
                self.assertTrue(all(d["stable_success"][rows] == 0))


class PredictorConsistency(unittest.TestCase):
    def test_offline_online(self):
        if not OPTIONS["dataset"] or not OPTIONS["runs"]:
            self.skipTest("no --dataset / --runs")
        from train_r3 import history_items, load_dataset_v3, windows

        d = load_dataset_v3(Path(OPTIONS["dataset"]))
        items = history_items(d)
        rows = np.where(d["split"] == "val")[0][:300]
        for run in OPTIONS["runs"]:
            pred = hn.load_predictor(Path(run))
            if isinstance(pred, hn.HistoryPredictor):
                win, lengths = windows(d, items, rows, pred.history_len)
                p_off, yaw_off = pred.predict_many(d["X"][rows], win, lengths)
                # on line: replay the rollout's items into the buffer up to each decision
                for k, r in enumerate(rows[:40]):
                    si, idx = int(d["seq_index"][r]), int(d["index"][r])
                    off = int(d["seq_offset"][si])
                    pred.reset()
                    for j in range(idx):
                        pred.update(items[off + j][: cn.SCHEMAS["v3"].n_state], items[off + j][cn.SCHEMAS["v3"].n_state:])
                    p_on, yaw_on = pred.predict(d["X"][r])
                    self.assertAlmostEqual(p_on, float(p_off[k]), places=5)
                    self.assertAlmostEqual(yaw_on, float(yaw_off[k]), places=5)
            else:
                p_off, _ = pred.predict_many(d["X"][rows])
                for k, r in enumerate(rows[:40]):
                    self.assertAlmostEqual(pred.predict(d["X"][r])[0], float(p_off[k]), places=5)
            # the checkpoint reloads to the same predictions
            pred2 = hn.load_predictor(Path(run))
            if isinstance(pred2, hn.HistoryPredictor):
                win, lengths = windows(d, items, rows, pred2.history_len)
                p2, _ = pred2.predict_many(d["X"][rows], win, lengths)
            else:
                p2, _ = pred2.predict_many(d["X"][rows])
            np.testing.assert_allclose(p2, p_off, atol=1e-6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--manifest", default=None, help="manifest name or path")
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    args, rest = parser.parse_known_args()
    OPTIONS["dataset"] = str(args.dataset) if args.dataset else None
    if args.manifest:
        m = args.manifest
        OPTIONS["manifest"] = m if m.endswith(".json") else str(R3 / "manifest" / f"manifest_{m}.json")
    OPTIONS["runs"] = [str(r) for r in args.runs]
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)


if __name__ == "__main__":
    main()
