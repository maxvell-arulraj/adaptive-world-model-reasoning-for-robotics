"""Network variants of round 9 for the ablation study.

* ``mlp`` / ``mlp_hist``: ``confidence_net.ConfidenceNet`` unchanged (a fully connected trunk, a flag head and a yaw
  head) on the current features, with the four hand-made history summaries appended for ``mlp_hist``.
* ``gru`` / ``lstm``: ``RecurrentNet``, the round 4 ``history_net.HistoryGRUNet`` with two options added: the recurrent
  cell (GRU or LSTM) and the pooling of the memory (``last``: the final hidden state of the last layer, as in round 4;
  ``last_mean``: the final hidden state concatenated with the mean of the outputs over the real items of the window).
  With ``cell="gru"`` and ``pooling="last"`` the network is the round 4 one (same layers, same sizes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import history_net as hn  # noqa: E402


class RecurrentNet(nn.Module):
    """Recurrent memory (GRU or LSTM) plus a decision network for the intervention logit; a current-state trunk for yaw."""

    def __init__(self, n_features: int, n_item: int, cell: str = "gru", hidden_size: int = 32, layers: int = 1, pooling: str = "last",
                 hidden: tuple[int, ...] = (128, 64), dropout: float = 0.1, yaw_hidden: tuple[int, ...] = (128, 64)):
        super().__init__()
        if cell not in ("gru", "lstm") or pooling not in ("last", "last_mean"):
            raise ValueError((cell, pooling))
        self.cell, self.hidden_size, self.pooling = cell, hidden_size, pooling
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(n_item, hidden_size, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.memory_size = hidden_size * (2 if pooling == "last_mean" else 1)
        self.decision, width = hn.mlp(self.memory_size + n_features, hidden, dropout)
        self.flag_head = nn.Linear(width, 1)
        self.yaw_trunk, ywidth = hn.mlp(n_features, yaw_hidden, dropout)
        self.yaw_head = nn.Linear(ywidth, 1)

    def memory(self, hist: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Pooled memory over the real items of each window; zeros for an empty history."""
        out = torch.zeros(hist.shape[0], self.memory_size, device=hist.device, dtype=hist.dtype)
        has = lengths > 0
        if has.any():
            packed = nn.utils.rnn.pack_padded_sequence(hist[has], lengths[has].cpu(), batch_first=True, enforce_sorted=False)
            seq, state = self.rnn(packed)
            h = (state[0] if self.cell == "lstm" else state)[-1]
            if self.pooling == "last":
                out[has] = h
            else:
                padded, n = nn.utils.rnn.pad_packed_sequence(seq, batch_first=True)
                mean = padded.sum(dim=1) / n.to(padded.device).unsqueeze(1).to(padded.dtype)
                out[has] = torch.cat([h, mean], dim=1)
        return out

    def forward(self, x: torch.Tensor, hist: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.memory(hist, lengths)
        logit = self.flag_head(self.decision(torch.cat([m, x], dim=1))).squeeze(-1)
        yaw = torch.tanh(self.yaw_head(self.yaw_trunk(x))).squeeze(-1)
        return logit, yaw
