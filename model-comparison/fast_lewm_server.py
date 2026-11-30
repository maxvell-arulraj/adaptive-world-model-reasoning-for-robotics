#!/usr/bin/env python3
"""Planning server of fast LeWM, run in the venv of ``model-fast-leworld-model`` (child process of ``actors.FastLeWMActor``).

The policy is built as in ``original-fast-leworld-model/eval.py`` with ``config/eval/cube.yaml``: the pickled
checkpoint ``Fast-lewm_ogb_object.ckpt`` (``swm.policy.AutoCostModel``), rollout consistency weight 0 with blocks per
step [2, 3], GRU modules in train mode and ``interpolate_pos_encoding`` (as eval.py does), plan horizon 1 of
5 blocks x 5 actions (25 simulator steps), receding horizon 1, ``stable_worldmodel`` 0.0.6 ``CEMSolver`` (300 samples,
30 iterations, top 30, scale 1, seed 42), ImageNet image transform at 224, action ``StandardScaler`` of the dataset
actions (mean and population std, the values of ``model-adaptive-world-model/config/lewm_action_stats.json``, computed
over the same 2 000 000 rows minus the NaN rows).

Protocol on stdin / stdout: 8-byte length + ``np.savez`` payload. Requests: ``op=reset`` (new episode), ``op=plan`` with
``frame`` and ``goal`` (224 x 224 x 3 uint8) and ``n``: the first ``n`` actions of a fresh plan (raw OGBench actions,
not clipped), the solve time and the elite cost; ``op=quit``. Everything the libraries print goes to stderr (the
log of the caller).

``--fast-buffered`` (short-task replay evaluation): the first action of a plan comes from ``policy.get_action`` (image
transforms + CEM solve), the other ``n - 1`` are popped from the action buffer and put through the action scaler
without transforming the images again, as ``_install_fast_buffered_action_path`` of the fast LeWM ``eval.py`` does.
The reply then also holds ``solve_seconds`` (the ``get_action`` call that planned) and the md5 of the frame and the
goal as received (computed after the timing), so the caller can check that the planner got the right goal.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import time
from pathlib import Path

PROTO_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)                                        # library prints -> stderr, stdout stays the protocol channel
PROTO_IN = sys.stdin.buffer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / "model-fast-leworld-model" / "original-fast-leworld-model"
STABLEWM_HOME = Path(os.environ.get("STABLEWM_HOME", ROOT / "datasets" / "stablewm-data"))
CKPT = STABLEWM_HOME / "checkpoints" / "fast-lewm" / "Fast-lewm_ogb_object.ckpt"
STATS = ROOT / "model-adaptive-world-model" / "config" / "lewm_action_stats.json"
sys.path.insert(0, str(REPO))                        # jepa.py / module.py: classes of the pickled checkpoint

import numpy as np  # noqa: E402
import torch  # noqa: E402


def send(**arrays) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    PROTO_OUT.write(struct.pack("<Q", len(data)) + data)
    PROTO_OUT.flush()


def recv() -> dict | None:
    head = PROTO_IN.read(8)
    if len(head) < 8:
        return None
    n = struct.unpack("<Q", head)[0]
    data = PROTO_IN.read(n)
    z = np.load(io.BytesIO(data), allow_pickle=False)
    return {k: z[k] for k in z.files}


def build(args):
    import gymnasium as gym
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms
    from types import SimpleNamespace

    t0 = time.perf_counter()
    name = CKPT.name[: -len("_object.ckpt")]
    model = swm.policy.AutoCostModel(name, cache_dir=str(CKPT.parent)).to("cuda").eval()
    model.requires_grad_(False)
    blocks_per_step = [2, 3]
    for target in [model, *(m for m in model.modules() if m is not model and hasattr(m, "get_cost"))]:
        target.consistency_loss_weight = 0.0
        target.action_num_blocks_per_step = blocks_per_step
    for m in model.modules():
        if isinstance(m, torch.nn.GRU):
            m.train()
    model.interpolate_pos_encoding = True
    config = swm.PlanConfig(horizon=1, receding_horizon=1, action_block=25)
    solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=args.samples, var_scale=1.0, n_steps=args.iterations, topk=args.topk,
                                  device="cuda", seed=args.seed)
    tf = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                             transforms.Normalize(**spt.data.dataset_stats.ImageNet), transforms.Resize(size=224)])
    stats = json.loads(STATS.read_text())
    scaler = preprocessing.StandardScaler()
    scaler.mean_ = np.asarray(stats["mean"], np.float64)
    scaler.scale_ = np.asarray(stats["std_population"], np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = 5
    scaler.n_samples_seen_ = stats["rows"] - stats["nan_rows_dropped"]
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process={"action": scaler}, transform={"pixels": tf, "goal": tf})
    policy.set_env(SimpleNamespace(num_envs=1, action_space=gym.spaces.Box(-1.0, 1.0, shape=(1, 5), dtype=np.float32)))
    costs: list = []
    orig = solver.solve

    def solve(info_dict, init_action=None):
        out = orig(info_dict, init_action=init_action)
        if "costs" in out:
            costs.append(float(np.asarray(out["costs"], np.float64).reshape(-1)[0]))
        return out

    solver.solve = solve
    info = {"checkpoint": "$STABLEWM_HOME/" + CKPT.relative_to(STABLEWM_HOME).as_posix(), "samples": args.samples, "iterations": args.iterations, "topk": args.topk, "seed": args.seed,
            "plan": "horizon 1, action_block 25 (5 blocks x 5), receding 1, blocks per step [2, 3]", "swm": swm.__version__ if hasattr(swm, "__version__") else "0.0.6",
            "torch": torch.__version__, "load_seconds": round(time.perf_counter() - t0, 2),
            "parameters": int(sum(p.numel() for p in model.parameters()))}
    return policy, solver, costs, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--topk", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast-buffered", action="store_true", help="pop buffered actions without re-transforming the images (fast LeWM eval.py)")
    args = p.parse_args()
    policy, solver, costs, info = build(args)
    print(f"fast LeWM server ready: {json.dumps(info)}", file=sys.stderr, flush=True)
    send(info=np.array(json.dumps(info)))
    while True:
        req = recv()
        if req is None or str(req["op"]) == "quit":
            break
        if str(req["op"]) == "reset":
            solver.torch_gen.manual_seed(args.seed)          # same CEM draws for every scene, whatever the order
            policy._action_buffer.clear()
            policy._next_init = None
            send(ok=np.array(1))
            continue
        policy._action_buffer.clear()
        policy._next_init = None                             # horizon 1: nothing left to warm-start with
        base = {"pixels": req["frame"][None, None], "goal": req["goal"][None, None], "action": np.zeros((1, 1, 5), np.float32)}
        n = int(req["n"])
        t0 = time.perf_counter()
        if not args.fast_buffered:
            acts = [np.asarray(policy.get_action(dict(base)), np.float64).reshape(-1) for _ in range(n)]
            send(actions=np.stack(acts), seconds=np.float64(time.perf_counter() - t0), cost=np.float64(costs[-1] if costs else np.nan))
            continue
        acts = [np.asarray(policy.get_action(dict(base)), np.float64).reshape(-1)]
        solve_s = time.perf_counter() - t0
        for _ in range(n - 1):                               # the buffered path of the fast LeWM eval.py
            a = policy._action_buffer.popleft()
            a = a.reshape(*policy.env.action_space.shape)
            a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
            if "action" in policy.process:
                a = policy.process["action"].inverse_transform(a)
            acts.append(np.asarray(a, np.float64).reshape(-1))
        seconds = time.perf_counter() - t0
        send(actions=np.stack(acts), seconds=np.float64(seconds), solve_seconds=np.float64(solve_s), cost=np.float64(costs[-1] if costs else np.nan),
             goal_md5=np.array(hashlib.md5(np.ascontiguousarray(req["goal"]).tobytes()).hexdigest()),
             frame_md5=np.array(hashlib.md5(np.ascontiguousarray(req["frame"]).tobytes()).hexdigest()))


if __name__ == "__main__":
    main()
