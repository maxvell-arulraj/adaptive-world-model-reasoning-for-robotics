"""Inputs, networks and the closed-loop actor of the continuous policy baseline.

Inputs (``features``), from the 15 raw numbers of ``common.RAW_FIELDS``:

* ``raw``: the 15 numbers as they are (standardised with the training statistics);
* ``rel``: the quantities the expert decides on, written out: cube minus gripper, target minus cube, target minus
  gripper (metres), gripper and cube heights, the yaw errors with the 4-fold symmetry of the cube (gripper to cube,
  cube to target, as the oracle's ``shortest_yaw``), finger opening, opening velocity, contact, sine and cosine of the
  gripper yaw. 20 numbers.

Networks, all with the same output: a chunk of ``K`` actions (``K = 1`` is a plain one-step policy), each action being
four moves (``dx, dy, dz, dyaw``, regression) and one gripper logit (close when above 0):

* ``mlp``: the current state only;
* ``gru``: the last ``H`` states (oldest first, padded with the first state of the rollout), a GRU, an MLP head;
* ``transformer``: the last ``H`` states as tokens with a learned position embedding, a transformer encoder, then
  ``K`` learned query tokens decoded against the encoded history (the action-chunking decoder of ACT, without its
  CVAE: the expert is deterministic, so there is no style variable to model).

``PolicyActor`` puts a trained network in the actor seat of ``common.run_episode``: it keeps the history, and for a
chunk it either replans every step from the newest chunk (``first``), averages every chunk predicted for the current
step (``ens:<m>``, weights ``exp(-m * age)``, the temporal ensembling of ACT), or plays ``n`` actions of a chunk before
replanning (``open:<n>``).
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATURE_SETS = ("raw", "rel")
QUARTER = math.pi / 2


def wrap4(a: np.ndarray) -> np.ndarray:
    """An angle with the 4-fold symmetry of a cube, brought into [-pi/4, pi/4)."""
    return (a + QUARTER / 2) % QUARTER - QUARTER / 2


def features(raw: np.ndarray, kind: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    one = raw.ndim == 1
    r = raw[None] if one else raw
    if kind == "raw":
        f = r.copy()
    elif kind == "rel":
        g, gy, c, cy, t, ty = r[:, 0:3], r[:, 3], r[:, 7:10], r[:, 10], r[:, 11:14], r[:, 14]
        d_cube = wrap4(cy - gy)                       # the oracle aligns the gripper with the nearest cube face
        d_target = wrap4(ty - gy) - d_cube            # then turns the carried cube to the target yaw
        f = np.concatenate([c - g, t - c, t - g, g[:, 2:3], c[:, 2:3], d_cube[:, None], d_target[:, None],
                            np.sin(4 * d_cube)[:, None], np.cos(4 * d_cube)[:, None], r[:, 4:7],
                            np.sin(gy)[:, None], np.cos(gy)[:, None]], axis=1)
    else:
        raise ValueError(kind)
    return (f[0] if one else f).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------------------------
def mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class MLPPolicy(nn.Module):
    def __init__(self, in_dim: int, chunk: int, hidden: list[int], dropout: float = 0.0, **_):
        super().__init__()
        self.chunk = chunk
        self.net = mlp([in_dim, *hidden, 5 * chunk], dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x (B, F) or (B, H, F): the last state is used
        if x.dim() == 3:
            x = x[:, -1]
        return self.net(x).view(-1, self.chunk, 5)


class GRUPolicy(nn.Module):
    def __init__(self, in_dim: int, chunk: int, hidden: list[int], gru_hidden: int = 128, gru_layers: int = 1, dropout: float = 0.0, **_):
        super().__init__()
        self.chunk = chunk
        self.proj = nn.Sequential(nn.Linear(in_dim, gru_hidden), nn.ReLU())
        self.gru = nn.GRU(gru_hidden, gru_hidden, num_layers=gru_layers, batch_first=True)
        self.head = mlp([gru_hidden + in_dim, *hidden, 5 * chunk], dropout)     # the current state is also given directly

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x (B, H, F), oldest first
        h, _ = self.gru(self.proj(x))
        return self.head(torch.cat([h[:, -1], x[:, -1]], dim=1)).view(-1, self.chunk, 5)


class TransformerPolicy(nn.Module):
    def __init__(self, in_dim: int, chunk: int, history: int, d_model: int = 128, heads: int = 4, layers: int = 2,
                 dec_layers: int = 1, dropout: float = 0.1, **_):
        super().__init__()
        self.chunk = chunk
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, history, d_model))
        self.queries = nn.Parameter(torch.zeros(1, chunk, d_model))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        dec = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x (B, H, F), oldest first
        memory = self.encoder(self.proj(x) + self.pos[:, -x.shape[1]:])
        q = self.queries.expand(x.shape[0], -1, -1)
        return self.out(self.norm(self.decoder(q, memory)))


MODELS = {"mlp": MLPPolicy, "gru": GRUPolicy, "transformer": TransformerPolicy}


def build_model(cfg: dict, in_dim: int) -> nn.Module:
    kw = dict(in_dim=in_dim, chunk=cfg["chunk"], hidden=cfg["hidden"], dropout=cfg["dropout"], history=cfg["history"],
              gru_hidden=cfg["gru_hidden"], gru_layers=cfg["gru_layers"], d_model=cfg["d_model"], heads=cfg["heads"],
              layers=cfg["layers"], dec_layers=cfg["dec_layers"])
    return MODELS[cfg["model"]](**kw)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_action(out: np.ndarray, gripper_loss: str) -> np.ndarray:
    """Network output (…, 5) to OGBench commands: moves clipped to [-1, 1], gripper +1 (close) or -1 (open)."""
    a = np.clip(out, -1.0, 1.0).astype(np.float64)
    a[..., 4] = np.where(out[..., 4] > 0, 1.0, -1.0)
    return a


# ---------------------------------------------------------------------------------------------
# Closed-loop actor
# ---------------------------------------------------------------------------------------------
def load_run(run_dir: Path, checkpoint: str = "best") -> tuple[nn.Module, dict]:
    cfg = json.loads((run_dir / "config.json").read_text())
    state = torch.load(run_dir / f"model_{checkpoint}.pt", map_location="cpu", weights_only=True)
    model = build_model(cfg, len(cfg["feat_mean"]))
    model.load_state_dict(state)
    model.eval()
    return model, cfg


class PolicyActor:
    """A trained network as the ``actor`` of ``common.run_episode`` (one instance per rollout)."""

    def __init__(self, model: nn.Module, cfg: dict, execution: str | None = None):
        self.model, self.cfg = model, cfg
        self.mean, self.std = np.asarray(cfg["feat_mean"], np.float32), np.asarray(cfg["feat_std"], np.float32)
        self.H, self.K = cfg["history"] if cfg["model"] != "mlp" else 1, cfg["chunk"]
        self.execution = execution or ("first" if self.K == 1 else cfg.get("execution", "ens:0.0"))
        self.hist: deque = deque(maxlen=self.H)
        self.t = 0
        self.chunks: deque = deque(maxlen=self.K)        # (start step, chunk (K, 5) raw outputs)
        self.plan: list = []

    def see(self, raw: np.ndarray) -> None:
        f = (features(raw, self.cfg["features"]) - self.mean) / self.std
        if not self.hist:
            self.hist.extend([f] * self.H)                # padding with the first state, as in training
        self.hist.append(f)

    @torch.no_grad()
    def predict(self) -> np.ndarray:
        x = torch.from_numpy(np.stack(self.hist)[None])
        return self.model(x)[0].numpy()                   # (K, 5)

    def __call__(self, raw: np.ndarray) -> tuple[np.ndarray, bool]:
        if not self.hist:
            self.see(raw)
        mode = self.execution
        if mode == "first":
            out = self.predict()[0]
        elif mode.startswith("open:"):
            if not self.plan:
                self.plan = list(self.predict()[: int(mode.split(":")[1])])
            out = self.plan.pop(0)
        elif mode.startswith("ens:"):
            m = float(mode.split(":")[1])
            self.chunks.append((self.t, self.predict()))
            preds, weights = [], []
            for start, chunk in self.chunks:
                age = self.t - start
                if age < len(chunk):
                    preds.append(chunk[age])
                    weights.append(math.exp(-m * age))
            w = np.asarray(weights)[:, None] / sum(weights)
            p = np.asarray(preds)
            out = (w * p).sum(0)
            if self.cfg["gripper_loss"] == "bce":                             # mean closing probability, centred at 0
                out[4] = (w[:, 0] * (1 / (1 + np.exp(-p[:, 4])))).sum() - 0.5
        else:
            raise ValueError(mode)
        self.t += 1
        return to_action(np.asarray(out), self.cfg["gripper_loss"]), False
