"""Confidence network of the OpenJev router: feature schemas, labels, model, scaler and run-time predictor.

One small fully connected network reads the numbers behind the router's situation text, the cube's yaw
offset and the router's own answers, and gives two outputs:

* ``flag`` (rounds 1 and 2) or the intervention score (rounds 3 and 4): one logit, sigmoid at inference.
  Rounds 1 and 2 train it on the rule-disagreement label (next action against the rules, or axes or sign of
  the move wrong, or a step that goes past the remaining distance). Rounds 3 and 4 train it on the
  outcome-based intervention proxy of ``4.training-round-3/labels_v3.py``; the rule label stays as a
  diagnostic target. The binary decision is the score against a threshold stored in the run's config.
* ``yaw``: the yaw component of the OGBench action, in [-1, 1], that turns the gripper toward the cube.
  Trained on the geometric target clip(yaw_rel_sym / YAW_GAIN, -1, 1) on steps with open fingers only, and
  applied only while the router moves an empty gripper toward the cube (YAW_ACTIONS).

Feature schemas
---------------
The feature vector depends on the movement options the router was asked about, so it is versioned:

* ``v1``: the 77 features of rounds 1 and 2 (step ladder 1, 2, 5, 10, 20 cm of tests 8 to 10, five step
  probabilities per axis, no task context). Legacy datasets and checkpoints carry no schema field and are
  read as ``v1``.
* ``v3``: the schema of rounds 3 and 4 (step options 0.5 and 2 cm of tests 12 and 13, two step probabilities
  per axis) plus three task-context features (two-cube scene, cube 2 handled now, target height).

``build_features`` takes the schema; ``Scaler`` and ``Predictor`` refuse a dataset or checkpoint whose
schema differs from the one asked for (``SchemaMismatch``), so legacy artifacts stay loadable but can never
be mixed silently with the new ones. Old router answers are never relabelled as answers to the new
questions: a ``v1`` artifact is a ``v1`` artifact.

This module is imported by the dataset builders, the training scripts and the closed loops of tests 10 and
14, so the feature vector is built by one function everywhere. The rule words it needs (finger state, reach
of the cube) come from the stage 8 extraction script of the OpenJev experiment.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE8 = ROOT / "experiments/2.system-1-model-router-openjev/tests/8.test_episode_replay"
sys.path.insert(0, str(STAGE8))
from extract_episode import ACTIONS, reach_of  # noqa: E402

FINGER_STATES = ["open", "closing", "holding", "opening", "closed_empty"]
REACHES = ["between", "above", "away"]
ACTION_SLUGS = ["open", "above_cube", "lower_cube", "close", "lift", "above_target", "lower_target", "release", "finished"]
assert len(ACTION_SLUGS) == len(ACTIONS) == 9
XY_ACTIONS = {"move above the cube", "move above the target"}
Z_ACTIONS = {"lower the gripper onto the cube", "lower the cube onto the target", "lift the cube"}
YAW_ACTIONS = {"move above the cube", "lower the gripper onto the cube"}   # empty gripper moving toward the cube
YAW_GAIN_DEG = 3.33           # realized turn per unit of yaw command per step (1.dataset/measure_yaw_gain.py)
YAW_GAIN_RAD = math.radians(YAW_GAIN_DEG)
FLAG_THRESHOLD = 0.5
N_ACTION_VALUES = 5           # OGBench action: dx, dy, dz, dyaw, gripper

# Step ladders, fixed here on purpose: test 11 rewrites ``extract_episode.STEP_SIZES`` in place at run time, and the
# feature layout of a schema must not depend on which test was installed in the process.
LADDERS = {"v1": [1, 2, 5, 10, 20], "v3": [0.5, 2]}
CONTEXT_FEATURES = {"v1": [], "v3": ["two_cube", "handling_cube_2", "target_z_m"]}
DEFAULT_SCHEMA = "v1"        # legacy artifacts (rounds 1 and 2, test 10) carry no schema field


class SchemaMismatch(ValueError):
    """A dataset, scaler or checkpoint was built with another feature schema than the one asked for."""


class FeatureSchema:
    """Names and layout of one feature schema; ``n_state`` state features come before the router features."""

    def __init__(self, name: str, ladder: list, context: list[str]):
        self.name, self.ladder, self.context = name, list(ladder), list(context)
        self.step_keys = [f"{s} cm" for s in self.ladder]
        self.names = self._names()
        self.n = len(self.names)
        self.n_state = self.names.index("router_action_open")

    def _names(self) -> list[str]:
        names = [f"fingers_{f}" for f in FINGER_STATES]
        names += ["closure", "closure_velocity", "command", "contact"]
        names += ["gripper_z_m", "cube_z_m"]
        names += [f"cube_rel_gripper_{a}_m" for a in "xyz"]
        names += [f"target_rel_gripper_{a}_m" for a in "xyz"]
        names += [f"target_rel_cube_{a}_m" for a in "xyz"]
        names += ["at_target", "high", "above_target", "cube_on_table"]
        names += [f"reach_{r}" for r in REACHES]
        names += ["yaw_rel_sym_rad"]
        names += list(self.context)
        names += [f"router_action_{s}" for s in ACTION_SLUGS]
        names += [f"router_p_{s}" for s in ACTION_SLUGS]
        names += ["router_p_chosen"]
        names += ["move_asked", "move_axes_X", "move_axes_Y", "move_axes_XY", "move_vertical",
                  "move_p_axes_X", "move_p_axes_Y", "move_p_axes_XY",
                  "move_sign_X", "move_sign_Y", "move_p_plus_X", "move_p_plus_Y",
                  "move_step_X_cm", "move_step_Y_cm", "move_step_Z_cm"]
        names += [f"move_p_step_{ax}_{s}cm" for ax in "XYZ" for s in self.ladder]
        return names

    @property
    def state_names(self) -> list[str]:
        return self.names[: self.n_state]

    def record(self) -> dict:
        return {"schema": self.name, "n_features": self.n, "n_state": self.n_state, "step_ladder_cm": self.ladder,
                "context_features": self.context}


SCHEMAS = {name: FeatureSchema(name, LADDERS[name], CONTEXT_FEATURES[name]) for name in LADDERS}


def get_schema(schema: str | FeatureSchema | None) -> FeatureSchema:
    if schema is None:
        return SCHEMAS[DEFAULT_SCHEMA]
    if isinstance(schema, FeatureSchema):
        return schema
    if schema not in SCHEMAS:
        raise SchemaMismatch(f"unknown feature schema {schema!r}; known: {sorted(SCHEMAS)}")
    return SCHEMAS[schema]


def check_schema(found: str | None, wanted: str | FeatureSchema | None, what: str) -> FeatureSchema:
    """The schema of an artifact against the one asked for; a missing field means the legacy schema."""
    want = get_schema(wanted)
    have = found or DEFAULT_SCHEMA
    if have != want.name:
        raise SchemaMismatch(f"{what} was built with feature schema {have!r}, this code asks for {want.name!r}; "
                             "rebuild the artifact or load it with its own schema")
    return want


# Legacy aliases: the v1 layout, as the round 1 and 2 scripts and test 10 import them.
FEATURE_NAMES = SCHEMAS["v1"].names
N_FEATURES = SCHEMAS["v1"].n
STATE_FEATURES = SCHEMAS["v1"].n_state


# ---------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------
def default_context(state: dict, two_cube: bool = False, handling_cube_2: bool = False) -> dict:
    """Task-context values of the v3 schema for one perception dict (single-cube scene by default)."""
    target_z = float(state["target"]["position_xyz"][2]) if "target" in state else 0.0
    return {"two_cube": float(two_cube), "handling_cube_2": float(handling_cube_2), "target_z_m": target_z}


def build_observation(state: dict, fingers: str, schema: str | FeatureSchema | None = None, context: dict | None = None) -> np.ndarray:
    """The state block of the feature vector: what the history network sees of one past step (no router answer)."""
    sch = get_schema(schema)
    g = state["gripper"]
    x: list[float] = []
    x += [1.0 if fingers == f else 0.0 for f in FINGER_STATES]
    x += [float(g["closure"]), float(g["closure_velocity"]), float(g["command"]), float(g["contact_raw"])]
    x += [float(g["position_xyz"][2]), float(state["cube"]["position_xyz"][2])]
    x += [float(v) for v in state["cube_rel_gripper"]["delta_xyz"]]
    x += [float(v) for v in state["target_rel_gripper"]["delta_xyz"]]
    x += [float(v) for v in state["target_rel_cube"]["delta_xyz"]]
    x += [float(state["target_rel_cube"]["at_target"]), float(g["height_state"] == "high"),
          float(state["target_rel_gripper"]["state"] == "above_target"), float(state["cube"]["state"] == "on_table")]
    reach = reach_of(state)
    x += [1.0 if reach == r else 0.0 for r in REACHES]
    x += [float(state["cube_rel_gripper"]["yaw_rel_sym"])]
    if sch.context:
        ctx = context if context is not None else default_context(state)
        x += [float(ctx[name]) for name in sch.context]
    out = np.asarray(x, dtype=np.float32)
    assert out.shape == (sch.n_state,), (out.shape, sch.n_state)
    return out


def build_router_block(next_action: dict, movement_answers: dict | None, schema: str | FeatureSchema | None = None) -> np.ndarray:
    """The router block of the feature vector: the proposal and its probabilities."""
    sch = get_schema(schema)
    x: list[float] = []
    choice, probs = next_action["choice"], next_action["probabilities"] or {}
    x += [1.0 if choice == a else 0.0 for a in ACTIONS]
    x += [float(probs.get(a, 0.0)) for a in ACTIONS]
    x += [float(probs.get(choice, 0.0))]
    m = movement_answers or {}
    axes = m.get("axes", {}).get("choice")
    p_axes = m.get("axes", {}).get("probabilities", {})
    x += [1.0 if m else 0.0]
    x += [1.0 if axes == a else 0.0 for a in ("X", "Y", "XY")]
    x += [1.0 if "step_Z" in m else 0.0]
    x += [float(p_axes.get(a, 0.0)) for a in ("X", "Y", "XY")]

    def sign_value(ax: str) -> float:
        c = m.get(f"sign_{ax}", {}).get("choice")
        return 0.0 if c is None else (1.0 if c.startswith("+") else -1.0)

    def p_plus(ax: str) -> float:
        return float(m.get(f"sign_{ax}", {}).get("probabilities", {}).get(f"+{ax}", 0.0))

    def step_cm(ax: str) -> float:
        c = m.get(f"step_{ax}", {}).get("choice")
        return 0.0 if c is None else parse_step_cm(c)

    x += [sign_value("X"), sign_value("Y"), p_plus("X"), p_plus("Y"), step_cm("X"), step_cm("Y"), step_cm("Z")]
    for ax in "XYZ":
        ps = m.get(f"step_{ax}", {}).get("probabilities", {})
        x += [float(ps.get(key, 0.0)) for key in sch.step_keys]
    return np.asarray(x, dtype=np.float32)


def build_features(state: dict, fingers: str, next_action: dict, movement_answers: dict | None,
                   schema: str | FeatureSchema | None = None, context: dict | None = None) -> np.ndarray:
    """One feature vector from a perception dict, the rule finger state and the router's answers.

    ``state`` is the perception dict of one step (sections gripper, cube, cube_rel_gripper, target_rel_gripper,
    target_rel_cube), ``next_action`` holds ``choice`` and ``probabilities`` (the nine options),
    ``movement_answers`` holds, per movement question, ``choice`` and ``probabilities`` (None when no
    movement question was asked). ``schema`` names the feature schema (legacy ``v1`` by default); ``context``
    gives the task-context values of schemas that have them (``default_context`` when omitted).
    """
    sch = get_schema(schema)
    out = np.concatenate([build_observation(state, fingers, sch, context), build_router_block(next_action, movement_answers, sch)])
    assert out.shape == (sch.n,), (out.shape, sch.n)
    return out


def parse_step_cm(choice: str) -> float:
    """"0.5 cm" -> 0.5, "2 cm" -> 2.0; the first token of a step answer, fractional values accepted."""
    return float(str(choice).split()[0])


# ---------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------
def yaw_target(yaw_rel_sym_rad: float) -> float:
    """Yaw command that turns the gripper toward the cube: the whole offset at once, saturated at one unit."""
    return float(max(-1.0, min(1.0, yaw_rel_sym_rad / YAW_GAIN_RAD)))


def labels_from_score(ok: bool, movement: dict | None) -> dict:
    """Sub-labels and the flag of one step from the replay verdicts (rule disagreement).

    ``ok`` is the next-action verdict, ``movement`` the stage 8 ``score_movement`` dict (None when no move was
    scored: wrong next action, or an action without a move). The flag (option A) is set by a wrong next
    action, wrong axes, a wrong sign or a step that goes past the remaining distance. A short step (smaller
    than the expected one) is not a flag; it is kept as its own sub-label for reporting. Step answers are
    parsed as floats, so the fractional options of tests 11 to 13 ("0.5 cm") are read correctly.
    """
    out = {"na_wrong": int(not ok), "axes_wrong": 0, "sign_wrong": 0, "overshoot": 0, "short": 0}
    if movement is not None:
        out["axes_wrong"] = int(movement.get("axes") is False)
        out["sign_wrong"] = int(any(not s for s in movement.get("signs", [])))
        for s in movement.get("steps", []):
            got = parse_step_cm(s["got"])
            if got > float(s["remaining"]) + 1e-9:
                out["overshoot"] = 1
            elif got < float(s["expected"]) - 1e-9:
                out["short"] = 1
    out["flag"] = int(out["na_wrong"] or out["axes_wrong"] or out["sign_wrong"] or out["overshoot"])
    out["any_wrong"] = int(out["flag"] or out["short"])
    return out


# ---------------------------------------------------------------------------------------------
# Model and scaler
# ---------------------------------------------------------------------------------------------
class ConfidenceNet(nn.Module):
    """Fully connected trunk with a flag head (one logit) and a yaw head (tanh, in [-1, 1])."""

    def __init__(self, n_features: int = N_FEATURES, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.trunk = nn.Sequential(*layers)
        self.flag_head = nn.Linear(width, 1)
        self.yaw_head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.flag_head(h).squeeze(-1), torch.tanh(self.yaw_head(h)).squeeze(-1)


class Scaler:
    """Standardization fitted on the training features; binary columns (values in {0, 1}) are left as they are."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, schema: str | FeatureSchema | None = None):
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)
        self.schema = get_schema(schema)
        assert len(self.mean) == self.schema.n, (len(self.mean), self.schema.n)

    @classmethod
    def fit(cls, x: np.ndarray, schema: str | FeatureSchema | None = None) -> "Scaler":
        mean, std = x.mean(axis=0), x.std(axis=0)
        binary = np.all((x == 0) | (x == 1), axis=0)
        mean[binary], std[binary] = 0.0, 1.0
        std[std < 1e-6] = 1.0
        return cls(mean, std, schema)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"schema": self.schema.name, "feature_names": self.schema.names,
                                    "mean": self.mean.tolist(), "std": self.std.tolist()}, indent=1))

    @classmethod
    def load(cls, path: Path, schema: str | FeatureSchema | None = None) -> "Scaler":
        path = Path(path)
        d = json.loads(path.read_text())
        sch = check_schema(d.get("schema"), schema, f"scaler {path}")
        if d["feature_names"] != sch.names:
            raise SchemaMismatch(f"feature list of the scaler {path} differs from schema {sch.name!r}")
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]), sch)


class Predictor:
    """Loads a training run (config, scaler, best checkpoint) and answers one step at a time.

    The run's config names its feature schema (legacy runs: none, read as ``v1``); the scaler and the checkpoint
    are checked against it. ``threshold`` is the decision threshold stored by the training run (0.5 for the
    legacy rounds, the validation-chosen value for round 3).
    """

    def __init__(self, run_dir: Path, device: str = "cpu", checkpoint: str = "checkpoint_best.pt"):
        run_dir = Path(run_dir)
        self.run_dir = run_dir
        self.config = json.loads((run_dir / "config.json").read_text())
        self.schema = get_schema(self.config.get("schema", DEFAULT_SCHEMA))
        self.scaler = Scaler.load(run_dir / "scaler.json", self.schema)
        self.model = ConfidenceNet(self.schema.n, tuple(self.config["hidden"]), self.config["dropout"])
        state = torch.load(run_dir / checkpoint, map_location=device)
        first = state["model"]["trunk.0.weight"].shape[1]
        if first != self.schema.n:
            raise SchemaMismatch(f"checkpoint {run_dir / checkpoint} takes {first} features, schema {self.schema.name!r} has {self.schema.n}")
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.device = device
        self.threshold = float(self.config.get("threshold", FLAG_THRESHOLD))
        self.target = self.config.get("target", "rule_flag")

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        """(score in [0, 1] of the flag or intervention head, yaw command in [-1, 1]) for one feature vector."""
        x = torch.from_numpy(self.scaler.transform(features[None, :])).to(self.device)
        with torch.no_grad():
            logit, yaw = self.model(x)
        return float(torch.sigmoid(logit)[0]), float(yaw[0])

    def predict_many(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(self.scaler.transform(features)).to(self.device)
        with torch.no_grad():
            logit, yaw = self.model(x)
        return torch.sigmoid(logit).cpu().numpy(), yaw.cpu().numpy()

    # The run-time interface shared with the history predictor of round 4 (history_net.py): the current-state
    # network keeps no history, so the updates are no-ops.
    def reset(self) -> None:
        pass

    def update(self, observation: np.ndarray, executed_action) -> None:
        pass

    def judge(self, features: np.ndarray) -> dict:
        score, yaw = self.predict(features)
        return {"score": score, "yaw": yaw, "threshold": self.threshold, "intervene": bool(score >= self.threshold)}
