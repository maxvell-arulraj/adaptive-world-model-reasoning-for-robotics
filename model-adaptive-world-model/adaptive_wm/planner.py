"""The world-model branch: LeWM + CEM toward a goal image, the executed block, warm start and records.

One call of ``plan`` = one CEM solve of ``horizon`` action blocks (5 blocks of 5 steps = 25 simulator steps, as in the
LeWM evaluation) from the current frame toward the goal frame of ``goals.ExpertGoals``. The plan is turned back into
OGBench actions (``ActionNormalizer.from_blocks``, then clipped to [-1, 1], the action box of the router and of the
LeWM training data; with ``action_box=True`` the CEM candidates are already kept inside that box while they are scored,
so the clip changes nothing and the executed actions are the planned ones) and the
first ``exec_steps`` actions are returned (default 5 = one block = one latent transition of the model); the loop executes
them without asking System 1 in between, then hands back to System 1. When the next plan follows directly (the gate
rejects again at the first System 1 step after the block), the unexecuted blocks of the previous plan warm-start the
new one (``PlanConfig.warm_start`` of ``stable_worldmodel``).

Every plan is recorded: goal (expert step, stage, match), elite cost of the last CEM iteration, latent distance from the
start frame to the goal, planning time, the executed actions before and after clipping; after the block the latent
distance of the new frame to the same goal is added (``after_block``), so that the records show whether the branch
moved the scene toward its goal in the model's own space.
"""
from __future__ import annotations

import numpy as np
import torch

from .cem import CEMSolver
from .goals import ExpertGoals
from .world_model import FRAMESKIP, LeWorldModel


class WorldModelBranch:
    def __init__(self, wm: LeWorldModel, horizon: int = 5, exec_steps: int = 5, num_samples: int = 300, n_steps: int = 30, topk: int = 30,
                 var_scale: float = 1.0, seed: int = 42, goal_offset: int = 25, warm_start: bool = True, action_box: bool = False):
        if not 1 <= exec_steps <= horizon * FRAMESKIP:
            raise ValueError(f"exec_steps {exec_steps} outside 1..{horizon * FRAMESKIP}")
        self.wm = wm
        self.horizon, self.exec_steps, self.goal_offset, self.warm_start = horizon, exec_steps, goal_offset, warm_start
        low = high = None
        if action_box:                                 # raw OGBench box [-1, 1] in the normalized space, tiled over the 5 steps of a block
            n = wm.normalizer
            low = np.tile((-1.0 - n.mean) / n.std, FRAMESKIP)
            high = np.tile((1.0 - n.mean) / n.std, FRAMESKIP)
        self.solver = CEMSolver(wm, horizon=horizon, action_dim=wm.action_block_dim, num_samples=num_samples, var_scale=var_scale,
                                n_steps=n_steps, topk=topk, device=wm.device, seed=seed, action_low=low, action_high=high)
        self.settings = {"horizon_blocks": horizon, "frameskip": FRAMESKIP, "exec_steps": exec_steps, "num_samples": num_samples,
                         "iterations": n_steps, "topk": topk, "var_scale": var_scale, "seed": seed, "goal_offset": goal_offset,
                         "warm_start": warm_start, "action_box": action_box,
                         "goal_source": "expert frame of the scene's dataset episode (LeWM eval protocol)"}
        self.goals: ExpertGoals | None = None
        self.reset()

    def reset(self, episode: int | None = None, goals=None) -> None:
        """New episode: ``goals`` = a goal source with ``goal_for(entry)`` (e.g. the expert-rollout goals of
        ``model-comparison``), otherwise ``ExpertGoals`` of the dataset ``episode``."""
        if goals is not None:
            self.goals = goals
            self.settings["goal_source"] = getattr(goals, "description", type(goals).__name__)
        elif episode is not None:
            self.goals = ExpertGoals(episode, self.goal_offset)
            self.settings["goal_source"] = "expert frame of the scene's dataset episode (LeWM eval protocol)"
        self.rest: torch.Tensor | None = None
        self.n_plans = 0
        self.last_record: dict | None = None

    def _latent_distance(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(((a - b) ** 2).sum())          # the criterion of JEPA.get_cost (sum of squared differences)

    def plan(self, frame: np.ndarray, entry: dict, step: int, consecutive: bool) -> tuple[list[list[float]], dict]:
        """Actions to execute now (``exec_steps`` of them) and the plan record."""
        if self.goals is None:
            raise RuntimeError("reset(episode) must be called before plan()")
        goal = self.goals.goal_for(entry)
        px = self.wm.preprocess(frame[None])           # (1, 3, 224, 224)
        gx = self.wm.preprocess(goal["frame"][None])
        info = {"pixels": px.view(1, 1, *px.shape[1:]), "goal": gx.view(1, 1, *gx.shape[1:]),
                "action": torch.zeros(1, 1, self.wm.action_block_dim, device=self.wm.device)}
        init = self.rest if (self.warm_start and consecutive and self.rest is not None) else None
        out = self.solver.solve(info, init)
        blocks = out["actions"][0].numpy()             # (horizon, 25) normalized
        raw = self.wm.normalizer.from_blocks(blocks)   # (horizon * 5, 5)
        clipped = np.clip(raw, -1.0, 1.0)
        n_blocks_done = self.exec_steps // FRAMESKIP
        self.rest = out["actions"][:, n_blocks_done:] if (self.exec_steps % FRAMESKIP == 0 and n_blocks_done < self.horizon) else None
        with torch.inference_mode():
            e_start, e_goal = self.wm.embed(frame[None]), self.wm.embed(goal["frame"][None])
        self.n_plans += 1
        record = {"plan_id": self.n_plans, "step": step, "warm_started": init is not None, "goal_index": goal["goal_index"],
                  "match_index": goal["match_index"], "stage": goal["stage"], "goal_stage": goal["goal_stage"], "match_how": goal["how"],
                  "goal_gripper_xyz": goal["goal_gripper_xyz"], "goal_cube_xyz": goal["goal_cube_xyz"],
                  "elite_cost": out["elite_cost"], "cost_first_iteration": out["history"][0]["elite_cost"],
                  "start_goal_distance": self._latent_distance(e_start, e_goal), "plan_seconds": round(out["seconds"], 3),
                  "exec_steps": self.exec_steps, "executed_raw": raw[: self.exec_steps].round(4).tolist(),
                  "executed": clipped[: self.exec_steps].round(4).tolist(), "clipped_values": int((np.abs(raw[: self.exec_steps]) > 1.0).sum())}
        self._goal_emb = e_goal
        self.last_record = record
        return clipped[: self.exec_steps].round(4).tolist(), record

    def after_block(self, frame: np.ndarray) -> float:
        """Latent distance of the frame reached after the executed block to the goal of the last plan."""
        with torch.inference_mode():
            d = self._latent_distance(self.wm.embed(frame[None]), self._goal_emb)
        if self.last_record is not None:
            self.last_record["after_block_goal_distance"] = d
        return d
