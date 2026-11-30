"""Controllers that take the seat of System 1 in ``adaptive_wm.loop.run_episode(mode="policy")``.

Interface (called by the loop): ``reset(goals)`` at the start of an episode, ``observe(obs, entry)`` at every visited
state (injection steps included: the history of a recurrent policy), ``act(obs, scene, entry, t) -> (action, record)``
when the controller drives, ``cancel()`` when a disturbance interrupts (drops a committed plan), ``summary()`` at the
end, ``settings`` for the run files. ``record["seconds"]`` = decision time of this step (planning included).

* ``ContinuousActor``: a trained network of ``model-continuous-policy-network`` (``policy_lib.PolicyActor``, CPU).
* ``LeWMActor``: LeWM + CEM alone, the blocks of ``model-adaptive-world-model`` (``WorldModelBranch``): every
  ``exec_steps`` steps a new CEM plan toward the goal frame of ``light.RolloutGoals``; the next plan is warm-started
  with the unexecuted blocks of the previous one (``PlanConfig.warm_start``).
* ``FastLeWMActor``: fast LeWM + CEM alone; the planner runs in the venv of ``model-fast-leworld-model``
  (``fast_lewm_server.py``, a child process: its pickled checkpoint needs that venv), this side sends the current and
  goal frames and receives the actions.

Two execution modes of the world-model controllers:

* full-task comparison (defaults, ``run_compare.py``): a new plan every ``exec_steps`` = 5 steps, actions clipped to
  [-1, 1] and rounded to 4 decimals;
* original protocol (``exec_clip=False``, ``exec_steps=25``, used by ``replay_eval.py``): as ``eval.py`` of each
  project with ``config/eval/cube.yaml``, the whole plan (25 simulator steps) is executed before the next plan, and the
  actions come back through the action scaler (``StandardScaler.inverse_transform``: population std, float64) and go to
  the simulator as they are (the OGBench env clips the resulting targets, not the action). The rendering of the current
  frame is timed apart (``render_seconds``) so it can be left out of the controller time, and after the timing the
  frames given to the planner are fingerprinted (``frame_md5``, ``goal_md5``) to check the goal.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import light


class ContinuousActor:
    name = "continuous_policy"

    def __init__(self, run: str = "A_mlp-rel-bce_seed0", checkpoint: str = "best"):
        sys.path.insert(0, str(light.CONTINUOUS))
        import torch

        import common as c
        import policy_lib as pl

        torch.set_num_threads(2)
        self.c, self.pl = c, pl
        self.run_dir = light.CONTINUOUS / "train_runs" / run
        self.model, self.cfg = pl.load_run(self.run_dir, checkpoint)
        self.settings = {"name": self.name, "run": str(self.run_dir.relative_to(light.ROOT)), "checkpoint": checkpoint,
                         "model": self.cfg["model"], "history": self.cfg.get("history"), "chunk": self.cfg["chunk"],
                         "why": "best validation score of the continuous-policy study (final/finalists.json: 'MLP')"}
        self.reset()

    def reset(self, goals=None) -> None:
        self.actor = self.pl.PolicyActor(self.model, self.cfg)
        self.raw, self.seconds = None, []

    def observe(self, obs, entry) -> None:
        self.raw = self.c.raw_from_record(obs.rec)
        self.actor.see(self.raw)

    def cancel(self) -> None:
        pass

    def act(self, obs, scene, entry, t):
        t0 = time.perf_counter()
        action, _ = self.actor(self.raw)
        dt = time.perf_counter() - t0
        self.seconds.append(dt)
        return [float(v) for v in action], {"seconds": dt, "planned": False}

    def summary(self) -> dict:
        return {"name": self.name, "decisions": len(self.seconds), "decision_ms_mean": round(1000 * float(np.mean(self.seconds)), 3) if self.seconds else None}


class _PlanningActor:
    """Shared part of the two world-model controllers: commit ``exec_steps`` actions per plan, then plan again."""

    name = "planner"

    def reset(self, goals=None) -> None:
        if goals is None:
            raise ValueError(f"{self.name} needs a goal source")
        self.goals = goals
        self.queue: list = []
        self.plans: list[dict] = []
        self.steps = 0

    def observe(self, obs, entry) -> None:
        pass

    def cancel(self) -> None:
        self.queue = []

    def _plan(self, frame, entry, t) -> tuple[list, dict]:
        raise NotImplementedError

    fingerprint = False                  # replay_eval.py: md5 of the frames given to the planner (computed after the timing)
    PLAN_KEYS = ("plan_seconds", "goal_index", "match_index", "stage", "how", "match_how", "elite_cost", "call_seconds", "solve_seconds",
                 "roundtrip_seconds", "cost_first_iteration", "n_actions", "finite", "max_abs_action", "clipped_values", "goal_md5_server",
                 "frame_md5_server")

    def act(self, obs, scene, entry, t):
        t0 = time.perf_counter()
        rec = {"planned": False}
        frame = None
        if not self.queue:
            t_r = time.perf_counter()
            frame = scene.env.render(camera="front_pixels")
            render_s = time.perf_counter() - t_r
            actions, plan = self._plan(frame, entry, t)
            self.queue = [list(a) for a in actions]
            self.plans.append(plan)
            self._last_frame = frame
            rec = {"planned": True, "plan_id": len(self.plans), "render_seconds": render_s, **{k: plan[k] for k in self.PLAN_KEYS if k in plan}}
        action = self.queue.pop(0)
        self.steps += 1
        rec["seconds"] = time.perf_counter() - t0
        if frame is not None and self.fingerprint and getattr(self, "_goal_frame", None) is not None:
            rec["frame_md5"] = hashlib.md5(np.ascontiguousarray(frame).tobytes()).hexdigest()
            rec["goal_md5"] = hashlib.md5(np.ascontiguousarray(self._goal_frame).tobytes()).hexdigest()
        return action, rec

    @staticmethod
    def _action_report(raw: np.ndarray) -> dict:
        return {"n_actions": int(len(raw)), "finite": bool(np.isfinite(raw).all()), "max_abs_action": round(float(np.abs(raw).max()), 4),
                "clipped_values": int((np.abs(raw) > 1.0).sum())}

    def summary(self) -> dict:
        ps = [p["plan_seconds"] for p in self.plans]
        return {"name": self.name, "plans": len(self.plans), "executed_steps": self.steps,
                "plan_seconds_mean": round(float(np.mean(ps)), 3) if ps else None, "plan_seconds_p95": round(float(np.percentile(ps, 95)), 3) if ps else None,
                "clipped_values": sum(p.get("clipped_values", 0) for p in self.plans)}


class LeWMActor(_PlanningActor):
    name = "lewm_cem"

    def __init__(self, device: str = "cuda:0", samples: int = 300, iterations: int = 30, topk: int = 30, box: bool = False,
                 horizon: int = 5, exec_steps: int = 5, seed: int = 42, exec_clip: bool = True):
        from adaptive_wm import paths
        from adaptive_wm.planner import WorldModelBranch
        from adaptive_wm.world_model import LeWorldModel

        stats_path = paths.CONFIG_DIR / "lewm_action_stats.json"
        wm = LeWorldModel(paths.LEWM_CHECKPOINT, device, stats_path)
        self.seed, self.exec_steps, self.exec_clip = seed, exec_steps, exec_clip
        stats = json.loads(stats_path.read_text())
        self.scale = np.asarray(stats["std_population"], np.float64)     # StandardScaler of the original eval.py: population std
        self.mean = np.asarray(stats["mean"], np.float64)
        self.branch = WorldModelBranch(wm, horizon, exec_steps, samples, iterations, topk, 1.0, seed, 25, True, box)
        self.settings = {"name": self.name, **self.branch.settings, "exec_clip": exec_clip, "load": wm.load_report,
                         "note": "upstream LeWM CEM settings (300 samples, 30 iterations, top 30) unless changed; replan every exec_steps steps"
                                 + ("" if exec_clip else "; original protocol: plan executed unclipped through the action scaler")}

    def reset(self, goals=None) -> None:
        super().reset(goals)
        self.branch.reset(goals=goals)
        self.branch.solver.torch_gen.manual_seed(self.seed)      # same CEM draws for every scene, whatever the order
        self.settings["goal_source"] = goals.description

    def cancel(self) -> None:
        super().cancel()
        self.branch.rest = None

    def _plan(self, frame, entry, t):
        if self.exec_clip:
            return self.branch.plan(frame, entry, t, consecutive=bool(self.plans))
        return self._plan_upstream(frame, entry, t)

    def _plan_upstream(self, frame, entry, t):
        """``original-lewm/eval.py`` semantics: one CEM solve of ``horizon`` blocks from the current frame toward the goal
        frame (no warm start: the receding horizon is the whole plan), the blocks unrolled into simulator actions and put
        back through the action scaler; the first ``exec_steps`` actions are returned unclipped and unrounded."""
        import torch

        goal = self.goals.goal_for(entry)
        wm = self.branch.wm
        t0 = time.perf_counter()
        px, gx = wm.preprocess(frame[None]), wm.preprocess(goal["frame"][None])
        info = {"pixels": px.view(1, 1, *px.shape[1:]), "goal": gx.view(1, 1, *gx.shape[1:]),
                "action": torch.zeros(1, 1, wm.action_block_dim, device=wm.device)}
        out = self.branch.solver.solve(info, None)
        blocks = out["actions"][0].numpy().astype(np.float64)              # (horizon, 25) normalized
        raw = blocks.reshape(-1, len(self.mean)) * self.scale + self.mean    # (horizon * 5, 5) OGBench actions
        call = time.perf_counter() - t0
        self._goal_frame = goal["frame"]
        executed = raw[: self.exec_steps]
        rec = {"step": t, "plan_seconds": round(float(out["seconds"]), 4), "call_seconds": round(call, 4), "elite_cost": out["elite_cost"],
               "cost_first_iteration": out["history"][0]["elite_cost"], "goal_index": goal["goal_index"], "match_index": goal["match_index"],
               "stage": goal["stage"], "how": goal["how"], **self._action_report(executed)}
        return executed.tolist(), rec

    def warm_up(self, frame: np.ndarray, goal_frame: np.ndarray) -> float:
        """One untimed CEM solve (CUDA kernels and memory pools), counted with the model loading."""
        import torch

        wm = self.branch.wm
        t0 = time.perf_counter()
        px, gx = wm.preprocess(frame[None]), wm.preprocess(goal_frame[None])
        self.branch.solver.solve({"pixels": px.view(1, 1, *px.shape[1:]), "goal": gx.view(1, 1, *gx.shape[1:]),
                                  "action": torch.zeros(1, 1, wm.action_block_dim, device=wm.device)}, None)
        return time.perf_counter() - t0


def _send(pipe, **arrays) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    pipe.write(struct.pack("<Q", len(data)) + data)
    pipe.flush()


def _recv(pipe, timeout: float | None = None) -> dict:
    """One message of the server. ``timeout`` (seconds): raise ``TimeoutError`` when no message starts in time, so a
    hung server stops the lane (``run_all.sh`` then retries it) instead of blocking it for hours (seen once, 2026-11-22,
    after a GPU / system fault: the server never answered and its log stayed empty)."""
    if timeout is not None and not select.select([pipe], [], [], timeout)[0]:
        raise TimeoutError(f"fast LeWM server: no answer within {timeout:.0f} s (see its log)")
    head = pipe.read(8)
    if len(head) < 8:
        raise RuntimeError("fast LeWM server closed the pipe (see its log)")
    n = struct.unpack("<Q", head)[0]
    data = b""
    while len(data) < n:
        chunk = pipe.read(n - len(data))
        if not chunk:
            raise RuntimeError("fast LeWM server closed the pipe mid-message")
        data += chunk
    z = np.load(io.BytesIO(data), allow_pickle=False)
    return {k: z[k] for k in z.files}


class FastLeWMActor(_PlanningActor):
    name = "fast_lewm_cem"

    def __init__(self, log_path: Path, exec_steps: int = 5, samples: int = 300, iterations: int = 30, topk: int = 30, seed: int = 42,
                 exec_clip: bool = True, fast_buffered: bool = False):
        py = light.FAST / ".venv" / "bin" / "python"
        env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"}
        self.log = open(log_path, "a")
        args = [str(py), str(light.HERE / "fast_lewm_server.py"), "--samples", str(samples), "--iterations", str(iterations), "--topk", str(topk),
                "--seed", str(seed)] + (["--fast-buffered"] if fast_buffered else [])
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, cwd=str(light.FAST))
        try:
            ready = _recv(self.proc.stdout, timeout=600)          # normally ready in about 15 s
        except TimeoutError:
            self.proc.kill()
            raise
        self.exec_steps, self.exec_clip = exec_steps, exec_clip
        self.settings = {"name": self.name, "exec_steps": exec_steps, "exec_clip": exec_clip, "server": json.loads(str(ready["info"])),
                         "note": "fast LeWM evaluation settings (horizon 1 step of 5 blocks x 5 actions, blocks per step [2, 3], CEM 300 / 30 / top 30, "
                                 "stable_worldmodel 0.0.6 solver); replan every exec_steps steps"
                                 + ("" if exec_clip else "; original protocol: plan executed unclipped through the action scaler")}

    def reset(self, goals=None) -> None:
        super().reset(goals)
        _send(self.proc.stdin, op=np.array("reset"))
        _recv(self.proc.stdout, timeout=120)
        self.settings["goal_source"] = goals.description

    def _plan(self, frame, entry, t):
        goal = self.goals.goal_for(entry)
        self._goal_frame = goal["frame"]
        t0 = time.perf_counter()
        _send(self.proc.stdin, op=np.array("plan"), frame=np.asarray(frame, np.uint8), goal=np.asarray(goal["frame"], np.uint8), n=np.int32(25))
        out = _recv(self.proc.stdout, timeout=120)               # a plan takes about 0.3 s
        roundtrip = time.perf_counter() - t0
        raw = np.asarray(out["actions"], np.float64)
        rec = {"step": t, "plan_seconds": round(float(out["seconds"]), 4), "roundtrip_seconds": round(roundtrip, 4),
               "elite_cost": float(out["cost"]), "goal_index": goal["goal_index"], "match_index": goal["match_index"], "stage": goal["stage"],
               "how": goal["how"]}
        if "solve_seconds" in out:
            rec.update({"solve_seconds": round(float(out["solve_seconds"]), 4), "goal_md5_server": str(out["goal_md5"]),
                        "frame_md5_server": str(out["frame_md5"])})
        if not self.exec_clip:                                   # original protocol: unclipped, unrounded
            executed = raw[: self.exec_steps]
            rec.update({"call_seconds": round(roundtrip, 4), **self._action_report(executed)})
            return executed.tolist(), rec
        clipped = np.clip(raw, -1.0, 1.0)
        rec.update({"clipped_values": int((np.abs(raw[: self.exec_steps]) > 1.0).sum()), "executed": clipped[: self.exec_steps].round(4).tolist()})
        return clipped[: self.exec_steps].round(4).tolist(), rec

    def warm_up(self, frame: np.ndarray, goal_frame: np.ndarray) -> float:
        """One untimed plan in the server (CUDA kernels and memory pools), counted with the model loading."""
        t0 = time.perf_counter()
        _send(self.proc.stdin, op=np.array("plan"), frame=np.asarray(frame, np.uint8), goal=np.asarray(goal_frame, np.uint8), n=np.int32(25))
        _recv(self.proc.stdout, timeout=600)
        return time.perf_counter() - t0

    def close(self) -> None:
        try:
            _send(self.proc.stdin, op=np.array("quit"))
        except Exception:  # noqa: BLE001
            pass
        self.proc.wait(timeout=30)
