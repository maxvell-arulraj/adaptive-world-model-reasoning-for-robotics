"""The confidence network inside the closed loop: shared by the two setups of test 10.

A ``NetPolicy`` loads one training run of experiment 5 (config, scaler, best checkpoint) and judges one step
from the perception dict of the cube to handle, the rule finger state and the router's answers: it returns
the probability that the router is wrong, whether that probability reaches the threshold (escalation), and
the yaw command of the yaw head. The feature vector is built by the same function as in training
(``confidence_net.build_features``), so a state of the simulator is read exactly as a replayed step was.

How the outputs are applied (``closed_loop_net.py`` and ``stack_two_cubes_net.py``, policy ``openjev_net``):

* not escalated: the router's next action and move become the OGBench action as in test 9, and the yaw
  head fills the yaw slot while the router moves the empty gripper toward the cube (``YAW_ACTIONS``);
* escalated: the computed path is not implemented yet, so the rule policy of test 9 stands in for it
  (phase label and expected move), with the geometric yaw target in the yaw slot on the same actions, which
  is what the expert does during its approach.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NET_DIR = ROOT / "experiments" / "5.router-confidence-network"
sys.path.insert(0, str(NET_DIR))
import confidence_net as cn  # noqa: E402

YAW_ACTIONS = cn.YAW_ACTIONS
FINGER_FOR_RECORDS = [cn.STAGE8, cn.STAGE8 / "holdout", NET_DIR / "1.dataset" / "records"]


def records_path(episode: int) -> Path:
    """Stage 8 records of an episode: the stage 8 folder, its holdout, or the records of experiment 5."""
    for folder in FINGER_FOR_RECORDS:
        p = folder / f"episode-{episode}_steps.json"
        if p.exists():
            return p
    raise FileNotFoundError(f"no records for episode {episode}")


class NetPolicy:
    def __init__(self, run_dir: Path, threshold: float | None = None, device: str = "cpu"):
        self.run_dir = Path(run_dir)
        self.predictor = cn.Predictor(self.run_dir, device)
        self.threshold = self.predictor.threshold if threshold is None else float(threshold)

    def judge(self, state: dict, fingers: str, next_action: dict, movement_answers: dict | None) -> dict:
        t0 = time.perf_counter()
        features = cn.build_features(state, fingers, next_action, movement_answers)
        p_wrong, yaw = self.predictor.predict(features)
        return {"p_wrong": round(p_wrong, 4), "yaw": round(yaw, 4), "escalate": bool(p_wrong >= self.threshold),
                "threshold": self.threshold, "seconds": time.perf_counter() - t0}


def geometric_yaw(state: dict) -> float:
    """The yaw target itself (what the expert does): the whole symmetric offset at once, saturated at one unit."""
    return cn.yaw_target(state["cube_rel_gripper"]["yaw_rel_sym"])


def router_labels(choice: str, phase: str, movement_score: dict | None) -> dict:
    """Option A labels of a closed-loop step: the router's answer against the rule label and the expected move."""
    return cn.labels_from_score(choice == phase, movement_score)


def net_summary(states: list[dict], first_close_yaw_deg: float | None) -> dict:
    """Flag confusion along the run (router wrong per the rules against escalated), escalations, yaw figures."""
    judged = [s for s in states if s.get("network")]
    wrong = [bool(s["network"]["router_wrong"]) for s in judged]
    esc = [bool(s["network"]["escalate"]) for s in judged]
    tp = sum(w and e for w, e in zip(wrong, esc))
    fp = sum((not w) and e for w, e in zip(wrong, esc))
    fn = sum(w and (not e) for w, e in zip(wrong, esc))
    tn = sum((not w) and (not e) for w, e in zip(wrong, esc))
    yaw_cmds = [abs(s["action"]["values"][3]) for s in states if s.get("action")]
    attempts, previous = 0, None
    for s in states:
        f = s["router"]["fingers"]
        if f == "closing" and previous not in ("closing", "holding"):
            attempts += 1
        previous = f
    return {
        "judged_steps": len(judged), "router_wrong_per_rules": sum(wrong), "escalations": sum(esc),
        "flag_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "flag_recall": round(tp / (tp + fn), 3) if tp + fn else None, "flag_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "escalated_steps": [s["step"] for s in judged if s["network"]["escalate"]],
        "missed_router_mistakes": [s["step"] for s in judged if s["network"]["router_wrong"] and not s["network"]["escalate"]],
        "grasp_attempts": attempts,
        "yaw_offset_at_first_close_deg": first_close_yaw_deg,
        "steps_with_a_yaw_command": sum(1 for v in yaw_cmds if v > 0),
        "network_ms_mean": round(1000 * sum(s["network"]["seconds"] for s in judged) / len(judged), 2) if judged else None,
    }
