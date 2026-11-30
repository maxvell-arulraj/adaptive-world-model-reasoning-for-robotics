"""The confidence gate: a round 9 network of experiment 5 judging every System 1 proposal on line.

What the network was trained on (``10.training-round-9``, label specification v5.0 windows, round 6 mechanism roles):

* **rows** = the first step of a 12-step decision window that starts inside a grasp-retry chain (two or more grasp
  attempts on one cube), in the role ``problematic`` (label 1: the window shows an immediate error or no progress,
  failure types cube pushed, grip slipped, slow) or ``acceptable`` (label 0: a retry that recovers within 36 steps);
* **inputs** = the 71 features of schema v3 at that step (``confidence_net.build_features``: perception of the handled
  cube, finger state, task context, the router's next-action choice with its nine probabilities and its movement
  answers), the four causal summaries of ``labels_v3`` (steps since the last progress event, grasp attempts so far,
  steps in the current stage, hold losses so far) for the ``--summaries`` runs, and the history window of the last
  ``history_len`` (observation, executed action) items of the rollout (``history_net``);
* **output** = the probability that the window starting at this step is problematic under router continuation.

The gate therefore reads a high score as "the System 1 proposal should not be trusted here" and a low score as "accept
System 1". The score is computed at every step the router answers; it is **enforced** only inside a scope:

* ``retry`` (default): a failed grasp attempt on the handled cube has been observed (the hold was lost, or the fingers
  reported closed_empty, opening or open after a close, the failure rule of ``mechanisms_v6.attempts_of``) and the cube
  has not been held at the carry height since. This is the causal part of the training domain: the rows are windows of
  retry chains (two or more attempts), so a first attempt that goes well never appears in them;
* ``grasp``: any grasp attempt on the handled cube has started and the cube has not been held at the carry height
  since (it contains every training row, but also the first attempts that never fail, which the network never saw);
* ``all``: everywhere (as in test 14; the network saturates near 1 on approach and release states, far from its rows).

The summaries are computed by ``SummaryTracker``, a step-by-step copy of the causal part of
``labels_v3.label_rollout`` (same functions, same order), so that the on-line values equal the stored dataset columns
(checked by ``tests/test_gate.py`` on stored round 9 runs).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from . import paths

paths.add_paths()
import confidence_net as cn  # noqa: E402
import history_net as hn  # noqa: E402
import labels_v3 as lv  # noqa: E402
import models_v9 as mv9  # noqa: E402

SCHEMA = "v3"
SUMMARY_COLUMNS = ["steps_since_progress", "grasp_attempts_so_far", "steps_in_stage", "hold_losses_so_far"]
SUCCESS_STAGE = 4          # mechanisms_v6.SUCCESS_STAGE: held at the carry height or beyond = the grasp held
SCOPES = ("retry", "grasp", "all")


class SummaryTracker:
    """Causal summaries of ``labels_v3.label_rollout`` and the grasp-phase scope, one visited state at a time."""

    def __init__(self, params: lv.Params | None = None):
        self.p = params or lv.Params()
        self.reset()

    def reset(self) -> None:
        self.i = -1
        self.prev_m: dict | None = None
        self.prev_gs: int | None = None
        self.last_event = -1
        self.attempts = 0
        self.prev_fingers: str | None = None
        self.stage_start = 0
        self.hold_losses = 0
        self.attempt_cube: int | None = None      # cube of the current (last started) attempt
        self.attempt_succeeded = False            # that attempt reached the carry height held
        self.attempt_failed = False               # a failure of that attempt has been observed (mechanisms_v6 rule)
        self.failed_since_success: dict[int, bool] = {}   # per cube: a failed attempt since the cube was last held at the carry height

    def observe(self, entry: dict) -> dict:
        """Summaries of the newly visited state ``entry`` (the stored step format of ``rollout_loop``)."""
        self.i += 1
        i = self.i
        m = lv.measures(entry)
        gs = lv.global_stage(m)
        event = False if i == 0 else lv.step_event(self.prev_m, m, self.p)
        if event:
            self.last_event = i
        since = i - self.last_event if self.last_event >= 0 else i + 1
        f = entry["router"]["fingers"]
        new_attempt = f == "closing" and self.prev_fingers not in ("closing", "holding")
        if new_attempt:
            self.attempts += 1
            self.attempt_cube, self.attempt_succeeded, self.attempt_failed = m["cube"], False, False
        self.prev_fingers = f
        if i > 0 and gs != self.prev_gs:
            self.stage_start = i
        in_stage = i - self.stage_start
        hold_lost = i > 0 and self.prev_m["held"] and not m["held"]
        if hold_lost and not self.prev_m["at_target"]:
            self.hold_losses += 1
        same_cube = self.attempt_cube is not None and m["cube"] == self.attempt_cube
        if same_cube and m["held"] and lv.stage_of(m) >= SUCCESS_STAGE:
            self.attempt_succeeded = True
            self.failed_since_success[m["cube"]] = False
        # failure of the current attempt as mechanisms_v6.attempts_of observes it (steps after the first closing step):
        # the hold is lost, or the fingers report closed_empty, opening or open
        if same_cube and not new_attempt and not self.attempt_succeeded and not self.attempt_failed and (
                hold_lost or f in ("closed_empty", "opening", "open")):
            self.attempt_failed = True
            self.failed_since_success[m["cube"]] = True
        self.prev_m, self.prev_gs = m, gs
        in_grasp = bool(same_cube and not self.attempt_succeeded)
        return {"steps_since_progress": since, "grasp_attempts_so_far": self.attempts, "steps_in_stage": in_stage,
                "hold_losses_so_far": self.hold_losses, "stage": lv.stage_of(m), "global_stage": gs,
                "in_grasp_phase": in_grasp, "in_retry": bool(in_grasp and self.failed_since_success.get(m["cube"], False))}


def _checkpoint_of(run_dir: Path, rule: str) -> tuple[Path, int]:
    summary = json.loads((run_dir / "summary.json").read_text())
    epoch = int(summary["selection"][rule]["epoch"])
    path = {"best_ap": run_dir / "checkpoint_best_ap.pt", "best_loss": run_dir / "checkpoint_best_loss.pt",
            "last": run_dir / "checkpoint_last.pt"}.get(rule, run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt")
    return path, epoch


def load_calibration(run_dir: Path, rule: str) -> dict | None:
    """The threshold of a run written by ``calibrate_gate.py`` (``config/gate_calibration.json``), if any."""
    f = paths.CONFIG_DIR / "gate_calibration.json"
    if not f.exists():
        return None
    entry = json.loads(f.read_text()).get("runs", {}).get(Path(run_dir).name, {}).get(rule)
    return entry


class ConfidenceGate:
    """A round 9 run folder as an on-line gate: ``reset``, ``observe(entry)``, ``judge(...)``, ``update(...)``."""

    def __init__(self, run_dir: Path = paths.DEFAULT_GATE_RUN, checkpoint_rule: str = "smooth10", threshold: float | None = None,
                 scope: str = "retry", device: str = "cpu"):
        if scope not in SCOPES:
            raise ValueError(f"scope {scope!r} not in {SCOPES}")
        self.run_dir = Path(run_dir)
        self.config = json.loads((self.run_dir / "config.json").read_text())
        if self.config.get("round") != 9:
            raise ValueError(f"{self.run_dir} is not a round 9 run (config round {self.config.get('round')!r})")
        self.model_kind = self.config["model"]
        self.summaries = self.model_kind == "mlp_hist" or bool(self.config.get("summaries"))
        sch = cn.get_schema(SCHEMA)
        sc = json.loads((self.run_dir / "scaler.json").read_text())
        cn.check_schema(sc.get("schema"), SCHEMA, f"scaler {self.run_dir}")
        expected = list(sch.names) + (SUMMARY_COLUMNS if self.summaries else [])
        if sc["feature_names"] != expected or self.config["feature_names"] != expected:
            raise cn.SchemaMismatch(f"{self.run_dir}: feature list differs from schema v3 (+ summaries: {self.summaries})")
        self.mean, self.std = np.asarray(sc["mean"], np.float32), np.asarray(sc["std"], np.float32)
        self.recurrent = self.model_kind in ("gru", "lstm")
        self.history_len = int(self.config["history_len"]) if self.recurrent else 0
        if self.recurrent:
            self.history_scaler = hn.HistoryScaler.load(self.run_dir / "history_scaler.json")   # checks the 36 item names
            if self.config["history_items"] != hn.history_item_names():
                raise cn.SchemaMismatch(f"{self.run_dir}: history items differ from history_net")
            self.model = mv9.RecurrentNet(len(expected), int(self.config["n_item"]), self.model_kind, self.config["gru_hidden"],
                                          self.config["gru_layers"], self.config["pooling"], tuple(self.config["hidden"]), self.config["dropout"],
                                          tuple(self.config["hidden"]))
            self.buffer = hn.HistoryBuffer(self.history_len, int(self.config["n_item"]))
        else:
            self.model = cn.ConfidenceNet(len(expected), tuple(self.config["hidden"]), self.config["dropout"])
            self.buffer = None
        self.checkpoint_rule = checkpoint_rule
        self.checkpoint, self.epoch = _checkpoint_of(self.run_dir, checkpoint_rule)
        state = torch.load(self.checkpoint, map_location=device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.device = device
        cal = load_calibration(self.run_dir, checkpoint_rule)
        if threshold is None:
            if cal is None:
                raise ValueError(f"no threshold given and no calibration of {self.run_dir.name} ({checkpoint_rule}) in "
                                 f"{paths.CONFIG_DIR / 'gate_calibration.json'}: run calibrate_gate.py or pass --threshold")
            threshold = float(cal["threshold"])
            self.threshold_source = f"calibration: score at {cal['target_recall']:.0%} validation recall (val AP {cal['val_ap']:.3f})"
        else:
            self.threshold_source = "given"
        self.threshold = float(threshold)
        self.scope = scope
        self.tracker = SummaryTracker()
        self.last_summaries: dict | None = None

    def describe(self) -> dict:
        return {"run": str(self.run_dir), "name": self.config["name"], "seed": self.config["seed"], "model": self.model_kind,
                "summaries": self.summaries, "history_len": self.history_len, "checkpoint_rule": self.checkpoint_rule,
                "checkpoint": str(self.checkpoint), "epoch": self.epoch, "threshold": self.threshold, "threshold_source": self.threshold_source,
                "scope": self.scope, "target": self.config["target"], "label_meaning": "probability that the 12-step window starting at "
                "this step is problematic (immediate error or no progress) under router continuation; rows = grasp-retry windows"}

    # ------------------------------------------------------------------ on-line use
    def reset(self) -> None:
        self.tracker.reset()
        if self.buffer is not None:
            self.buffer.reset()
        self.last_summaries = None

    def observe(self, entry: dict) -> dict:
        """Call once per visited state, before ``judge`` (every state, whoever executes the step)."""
        self.last_summaries = self.tracker.observe(entry)
        return self.last_summaries

    def update(self, observation: np.ndarray, executed_action) -> None:
        """Call after every executed step with the observation block of the step and the action executed from it."""
        if self.buffer is not None:
            self.buffer.update(observation, executed_action)

    def feature_vector(self, features71: np.ndarray) -> np.ndarray:
        x = np.asarray(features71, np.float32)
        if self.summaries:
            s = self.last_summaries
            x = np.concatenate([x, np.asarray([s[c] for c in SUMMARY_COLUMNS], np.float32)])
        return x

    def score_many(self, x: np.ndarray, windows: np.ndarray | None = None, lengths: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Scores of unscaled feature rows (with the summary columns when the run uses them) and their raw windows."""
        xs = torch.from_numpy(((np.asarray(x, np.float32) - self.mean) / self.std).astype(np.float32)).to(self.device)
        with torch.no_grad():
            if self.recurrent:
                h = torch.from_numpy(self.history_scaler.transform(windows, lengths)).to(self.device)
                n = torch.from_numpy(np.asarray(lengths, dtype=np.int64)).to(self.device)
                logit, yaw = self.model(xs, h, n)
            else:
                logit, yaw = self.model(xs)
        return torch.sigmoid(logit).cpu().numpy(), yaw.cpu().numpy()

    def judge(self, features71: np.ndarray) -> dict:
        """The gate decision for one router proposal (``features71`` = ``confidence_net.build_features`` of the step)."""
        if self.last_summaries is None:
            raise RuntimeError("observe(entry) must be called before judge()")
        x = self.feature_vector(features71)[None, :]
        if self.recurrent:
            w, n = self.buffer.window()
            p, yaw = self.score_many(x, w[None], np.asarray([n]))
            hist = n
        else:
            p, yaw = self.score_many(x)
            hist = 0
        score = float(p[0])
        in_scope = {"all": True, "grasp": self.last_summaries["in_grasp_phase"], "retry": self.last_summaries["in_retry"]}[self.scope]
        above = score >= self.threshold
        reject = bool(above and in_scope)
        return {"score": score, "threshold": self.threshold, "above_threshold": bool(above), "in_scope": bool(in_scope),
                "decision": "reject" if reject else "accept", "intervene": reject, "yaw": float(yaw[0]), "history_len": int(hist),
                "summaries": {k: self.last_summaries[k] for k in SUMMARY_COLUMNS}, "in_grasp_phase": self.last_summaries["in_grasp_phase"],
                "in_retry": self.last_summaries["in_retry"]}


def threshold_at_recall(y: np.ndarray, p: np.ndarray, target: float = 0.9) -> float:
    """``eval_v9.threshold_at_recall``: the score of the validation positive row at the target recall."""
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[int(math.ceil(target * len(pos))) - 1])
