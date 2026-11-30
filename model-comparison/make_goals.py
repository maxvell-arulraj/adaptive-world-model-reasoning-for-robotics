#!/usr/bin/env python3
"""Expert rollout of every scene: goal frames for LeWM / fast LeWM and the expert reference row.

The OGBench cube oracle (``common.expert_action`` of the continuous policy: ``CubeMarkovOracle`` as a pure function
of the 15 raw numbers of the handled cube) drives each light scene of ``scenes_v1.json`` without disturbance until the
rules say ``finished`` (cube on its target, fingers open; two cubes: both placed) or the step cap of the scene. Every
visited frame (``front_pixels``, 224 x 224) is stored with the stage of the handled cube (``labels_v3.global_stage``),
the gripper and cube positions and the handled-cube index: ``goals/<scene id>.npz``. The settling check of the router
loop then gives the expert's stable success; ``goals/expert_reference.json`` keeps steps, stop and success per scene.

    MUJOCO_GL=egl <test 9 venv>/bin/python make_goals.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import light

sys.path.insert(0, str(light.CONTINUOUS))
import common as c  # noqa: E402  (continuous policy: raw observation and the expert oracle)

rl, lv = light.rl, light.lv


def expert_rollout(spec: dict) -> dict:
    rl.install_stage13()
    scene = light.make_scene(spec["kind"], spec["episodes"])
    rows = {"frames": [], "stage": [], "k": [], "gripper": [], "cube": []}
    stop, t0 = None, time.perf_counter()
    for t in range(spec["max_steps"] + 1):
        obs = scene.observe()
        entry = light.state_entry(scene, obs)
        rows["frames"].append(scene.env.render(camera="front_pixels"))
        rows["stage"].append(lv.global_stage(lv.measures(entry)))
        rows["k"].append(obs.k or 1)
        rows["gripper"].append(entry["gripper"]["position_xyz"])
        rows["cube"].append(entry["cube"]["position_xyz"])
        if scene.completion(obs)["rules_finished"]:
            stop = "finished"
            break
        if t >= spec["max_steps"]:
            stop = "step_cap"
            break
        action, _ = c.expert_action(c.raw_from_record(obs.rec))
        scene.step([float(v) for v in action])
    stable = None
    if stop == "finished":
        _, stable = rl.settle(scene, lambda line: None, t + 1)
    n = len(rows["stage"])
    light.GOALS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(light.GOALS_DIR / f"{spec['id']}.npz", frames=np.asarray(rows["frames"], np.uint8), stage=np.asarray(rows["stage"], np.int8),
                        k=np.asarray(rows["k"], np.int8), gripper=np.asarray(rows["gripper"], np.float32), cube=np.asarray(rows["cube"], np.float32),
                        n_steps=np.int32(n - 1))
    task = scene.task_check()
    return {"id": spec["id"], "kind": spec["kind"], "stop": stop, "steps": n - 1, "stable_success": bool(stable and stable["stable_success"]),
            "within_tolerance": bool(task["within_tolerance"]), "seconds": round(time.perf_counter() - t0, 2)}


def main() -> None:
    scenes = json.loads((light.HERE / "scenes_v1.json").read_text())["scenes"]
    out_path = light.GOALS_DIR / "expert_reference.json"
    done = {r["id"]: r for r in json.loads(out_path.read_text())["scenes"]} if out_path.exists() else {}
    for spec in scenes:
        if spec["id"] in done and (light.GOALS_DIR / f"{spec['id']}.npz").exists():
            continue
        r = expert_rollout(spec)
        done[r["id"]] = r
        print(json.dumps(r), flush=True)
        out_path.write_text(json.dumps({"note": "OGBench cube oracle, clean scene (disturbances are not applied to the expert), router-loop stop and settling check",
                                        "scenes": [done[s["id"]] for s in scenes if s["id"] in done]}, indent=1))
    ok = [r for r in done.values() if r["stable_success"]]
    print(f"expert: {len(ok)}/{len(done)} stable")


if __name__ == "__main__":
    main()
