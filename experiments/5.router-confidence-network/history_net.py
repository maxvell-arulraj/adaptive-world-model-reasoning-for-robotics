"""Round 4: a small causal GRU over the recent observations and executed actions, feeding a decision network.

Architecture (round 4 of the experiment README):

    recent observations and executed actions (a window of the last L steps of one rollout)
        -> GRU (one layer, hidden 32) -> memory summary
    memory summary + current state block + current router proposal and probabilities
        -> fully connected decision network (128, 64) -> intervention logit and score
    current state block + current proposal -> fully connected yaw trunk (128, 64) -> yaw command in [-1, 1]

The history item of step j is the observation block of schema v3 at j (31 features, ``confidence_net.build_observation``)
concatenated with the OGBench action executed from j (5 values); the current proposal never enters the history, and
the next observation never enters the inputs. The window of a decision at step i holds the items of steps
max(0, i - L) to i - 1 of the same rollout, right-padded with zeros, with its true length; an empty history (i = 0) gives
a zero memory. ``HistoryBuffer`` builds the same window on line, one ``update(observation, executed_action)`` per step and
``reset()`` on a simulator reset, so the inference inside the closed loop reproduces the training construction: fixed
rolling windows, never an unbounded recurrent state.

The yaw pathway depends on the current features only, as in round 3, so that the architectural change under test is the
memory of the intervention head.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

import confidence_net as cn

HISTORY_LEN = 16
HISTORY_SCHEMA = "v3"


def history_item_names(schema: str | cn.FeatureSchema = HISTORY_SCHEMA) -> list[str]:
    sch = cn.get_schema(schema)
    return list(sch.state_names) + [f"executed_{a}" for a in ("dx", "dy", "dz", "dyaw", "gripper")]


def window_of(seq: np.ndarray, i: int, length: int) -> tuple[np.ndarray, int]:
    """History window of a decision at row i of a rollout's item sequence (items 0..n-1): right-padded, with its length."""
    start = max(0, i - length)
    items = seq[start:i]
    out = np.zeros((length, seq.shape[1]), dtype=np.float32)
    out[: len(items)] = items
    return out, len(items)


class HistoryBuffer:
    """The on-line window: the last ``length`` (observation, executed action) items of the current rollout."""

    def __init__(self, length: int = HISTORY_LEN, n_item: int | None = None):
        self.length = length
        self.n_item = n_item or len(history_item_names())
        self.items: deque[np.ndarray] = deque(maxlen=length)

    def reset(self) -> None:
        self.items.clear()

    def update(self, observation: np.ndarray, executed_action) -> None:
        item = np.concatenate([np.asarray(observation, dtype=np.float32), np.asarray(executed_action, dtype=np.float32)])
        assert item.shape == (self.n_item,), (item.shape, self.n_item)
        self.items.append(item)

    def window(self) -> tuple[np.ndarray, int]:
        out = np.zeros((self.length, self.n_item), dtype=np.float32)
        for k, item in enumerate(self.items):
            out[k] = item
        return out, len(self.items)


class HistoryScaler:
    """Standardization of the history items, fitted on the training rollouts' items; binary columns untouched."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, names: list[str]):
        self.mean, self.std, self.names = mean.astype(np.float32), std.astype(np.float32), list(names)

    @classmethod
    def fit(cls, items: np.ndarray, names: list[str]) -> "HistoryScaler":
        mean, std = items.mean(axis=0), items.std(axis=0)
        binary = np.all((items == 0) | (items == 1), axis=0)
        mean[binary], std[binary] = 0.0, 1.0
        std[std < 1e-6] = 1.0
        return cls(mean, std, names)

    def transform(self, windows: np.ndarray, lengths: np.ndarray | int) -> np.ndarray:
        """Scale the real items of right-padded windows (padding stays zero)."""
        out = ((windows - self.mean) / self.std).astype(np.float32)
        lengths = np.atleast_1d(np.asarray(lengths))
        if windows.ndim == 2:
            out[int(lengths[0]):] = 0.0
            return out
        mask = np.arange(windows.shape[1])[None, :] < lengths[:, None]
        out[~mask] = 0.0
        return out

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"schema": HISTORY_SCHEMA, "item_names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist()}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "HistoryScaler":
        d = json.loads(Path(path).read_text())
        cn.check_schema(d.get("schema"), HISTORY_SCHEMA, f"history scaler {path}")
        if d["item_names"] != history_item_names():
            raise cn.SchemaMismatch(f"history item list of {path} differs from this module")
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]), d["item_names"])


def mlp(width_in: int, hidden: tuple[int, ...], dropout: float) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    width = width_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    return nn.Sequential(*layers), width


class HistoryGRUNet(nn.Module):
    """GRU memory plus a decision network for the intervention logit; a current-state trunk for the yaw command."""

    def __init__(self, n_features: int, n_item: int, gru_hidden: int = 32, gru_layers: int = 1, hidden: tuple[int, ...] = (128, 64),
                 dropout: float = 0.1, yaw_hidden: tuple[int, ...] = (128, 64)):
        super().__init__()
        self.n_features, self.n_item, self.gru_hidden = n_features, n_item, gru_hidden
        self.gru = nn.GRU(n_item, gru_hidden, num_layers=gru_layers, batch_first=True)
        self.decision, width = mlp(gru_hidden + n_features, hidden, dropout)
        self.flag_head = nn.Linear(width, 1)
        self.yaw_trunk, ywidth = mlp(n_features, yaw_hidden, dropout)
        self.yaw_head = nn.Linear(ywidth, 1)

    def memory(self, hist: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Final hidden state of the GRU over the real items of each window; zeros for an empty history."""
        out = torch.zeros(hist.shape[0], self.gru_hidden, device=hist.device, dtype=hist.dtype)
        has = lengths > 0
        if has.any():
            packed = nn.utils.rnn.pack_padded_sequence(hist[has], lengths[has].cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed)
            out[has] = h[-1]
        return out

    def forward(self, x: torch.Tensor, hist: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.memory(hist, lengths)
        logit = self.flag_head(self.decision(torch.cat([m, x], dim=1))).squeeze(-1)
        yaw = torch.tanh(self.yaw_head(self.yaw_trunk(x))).squeeze(-1)
        return logit, yaw


class HistoryPredictor:
    """Loads a round 4 run and judges one step at a time from its own rolling window (same construction as training)."""

    def __init__(self, run_dir: Path, device: str = "cpu", checkpoint: str = "checkpoint_best.pt"):
        run_dir = Path(run_dir)
        self.run_dir = run_dir
        self.config = json.loads((run_dir / "config.json").read_text())
        if self.config.get("model") != "gru":
            raise ValueError(f"{run_dir} is not a round 4 (gru) run: model {self.config.get('model')!r}")
        self.schema = cn.get_schema(self.config.get("schema"))
        self.scaler = cn.Scaler.load(run_dir / "scaler.json", self.schema)
        self.history_scaler = HistoryScaler.load(run_dir / "history_scaler.json")
        self.history_len = int(self.config["history_len"])
        self.buffer = HistoryBuffer(self.history_len, len(self.history_scaler.names))
        self.model = HistoryGRUNet(self.schema.n, len(self.history_scaler.names), self.config["gru_hidden"], self.config.get("gru_layers", 1),
                                   tuple(self.config["hidden"]), self.config["dropout"], tuple(self.config.get("yaw_hidden", self.config["hidden"])))
        state = torch.load(run_dir / checkpoint, map_location=device)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.device = device
        self.threshold = float(self.config.get("threshold", cn.FLAG_THRESHOLD))
        self.target = self.config.get("target", "outcome")

    def reset(self) -> None:
        self.buffer.reset()

    def update(self, observation: np.ndarray, executed_action) -> None:
        self.buffer.update(observation, executed_action)

    def predict_many(self, features: np.ndarray, windows: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(self.scaler.transform(features)).to(self.device)
        h = torch.from_numpy(self.history_scaler.transform(windows, lengths)).to(self.device)
        n = torch.from_numpy(np.asarray(lengths, dtype=np.int64)).to(self.device)
        with torch.no_grad():
            logit, yaw = self.model(x, h, n)
        return torch.sigmoid(logit).cpu().numpy(), yaw.cpu().numpy()

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        w, n = self.buffer.window()
        p, yaw = self.predict_many(features[None, :], w[None, :, :], np.asarray([n]))
        return float(p[0]), float(yaw[0])

    def judge(self, features: np.ndarray) -> dict:
        score, yaw = self.predict(features)
        return {"score": score, "yaw": yaw, "threshold": self.threshold, "intervene": bool(score >= self.threshold), "history_len": len(self.buffer.items)}


def load_predictor(run_dir: Path, device: str = "cpu"):
    """The predictor matching a run folder: round 4 (gru) or a current-state network (rounds 1 to 3)."""
    config = json.loads((Path(run_dir) / "config.json").read_text())
    if config.get("model") == "gru":
        return HistoryPredictor(run_dir, device)
    return cn.Predictor(run_dir, device)
