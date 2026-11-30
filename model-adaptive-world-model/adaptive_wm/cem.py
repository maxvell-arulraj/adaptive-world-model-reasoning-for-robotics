"""Cross-entropy-method planner: ``stable_worldmodel.solver.cem.CEMSolver`` (version 0.1.1, the version pinned in
``model-leworld-model/requirements.txt``) ported for one environment.

The package itself cannot be installed in the router venv (it pins ``transformers`` 4.57, the router needs 5.12), so the
``solve`` loop is reproduced line by line: a Gaussian over the (horizon, 25) normalized action blocks, initialised at
the warm-start prefix padded with zeros and a scale of ``var_scale``; at every iteration ``num_samples`` candidates are
drawn from one seeded ``torch.Generator``, the first candidate is replaced by the current mean, every candidate is
scored by the model's ``get_cost`` (``JEPA.get_cost`` of the clone), and the mean and the scale become the mean and the
standard deviation of the ``topk`` cheapest candidates. The defaults are those of ``original-lewm/config/eval/solver/
cem.yaml`` (300 samples, 30 iterations, top 30, scale 1) and of ``config/eval/cube.yaml`` (horizon 5, seed 42).

One optional addition, off by default (``action_low`` / ``action_high`` = None reproduces the upstream solver): a box
in the normalized space. When it is given, every sampled candidate is clamped into the box before it is scored, so the
model only scores action sequences the robot can execute (the elites, and therefore the mean, stay inside the box).
"""
from __future__ import annotations

import time

import torch


class CEMSolver:
    def __init__(self, model, horizon: int = 5, action_dim: int = 25, num_samples: int = 300, var_scale: float = 1.0, n_steps: int = 30,
                 topk: int = 30, device: str = "cuda", seed: int = 42, action_low=None, action_high=None):
        self.model = model
        self.horizon, self.action_dim = horizon, action_dim
        self.num_samples, self.var_scale, self.n_steps, self.topk = num_samples, var_scale, n_steps, topk
        self.device = device
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)
        self.dtype = torch.float32
        self.low = None if action_low is None else torch.as_tensor(action_low, dtype=self.dtype, device=device).view(1, 1, 1, -1)
        self.high = None if action_high is None else torch.as_tensor(action_high, dtype=self.dtype, device=device).view(1, 1, 1, -1)

    def init_action_distrib(self, actions: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        var = self.var_scale * torch.ones([1, self.horizon, self.action_dim], dtype=self.dtype)
        mean = torch.zeros([1, 0, self.action_dim], dtype=self.dtype) if actions is None else actions.to(self.dtype)
        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            mean = torch.cat([mean, torch.zeros([1, remaining, self.action_dim], dtype=self.dtype, device=mean.device)], dim=1)
        return mean, var

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """``info_dict``: tensors with a leading batch dimension of 1 (``pixels``, ``goal``, ``action``)."""
        t0 = time.perf_counter()
        mean, var = self.init_action_distrib(init_action)
        mean, var = mean.to(self.device), var.to(self.device)
        expanded = {}
        for k, v in info_dict.items():
            v = v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else None)
            expanded[k] = v.unsqueeze(1).expand(1, self.num_samples, *v.shape[1:])
        history = []
        final_cost = None
        for _ in range(self.n_steps):
            candidates = torch.randn(1, self.num_samples, self.horizon, self.action_dim, generator=self.torch_gen, device=self.device, dtype=self.dtype)
            candidates = candidates * var.unsqueeze(1) + mean.unsqueeze(1)
            if self.low is not None:
                candidates = torch.maximum(torch.minimum(candidates, self.high), self.low)
            candidates[:, 0] = mean
            costs = self.model.get_cost(expanded, candidates)
            assert costs.shape == (1, self.num_samples), costs.shape
            topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
            topk_candidates = candidates[torch.zeros_like(topk_inds), topk_inds]
            mean = topk_candidates.mean(dim=1)
            var = topk_candidates.std(dim=1)
            final_cost = float(topk_vals.mean())
            history.append({"elite_cost": final_cost, "best_cost": float(topk_vals[0, 0]), "mean_cost": float(costs.mean())})
        return {"actions": mean.detach().cpu(), "var": var.detach().cpu(), "elite_cost": final_cost, "history": history,
                "seconds": time.perf_counter() - t0}
