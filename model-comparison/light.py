"""Shared pieces of the model comparison: light scenes on the pixel-mode simulator and expert-rollout goal images.

**Light scenes.** A scene is built from the stored first state of a dataset episode only (as in
``model-continuous-policy-network/common.py``), so any episode of ``cube_single_expert.h5`` can be a scene, and the
router experiments' stage 8 records (episodes 101 to 130 only) are not needed. Unlike the light scenes of the
continuous policy, the simulator here is the **pixel-mode** environment of the router loop (``rollout_loop.make_env``,
``set_state.make_env2``): its rendered frames are coloured like the dataset frames LeWM was trained on (the dynamics do
not depend on that flag). One simulator per scene kind and process is reused (reset with seed 0, then the dataset
state is written into it).

**Goal images.** LeWM and fast LeWM plan toward a goal image. Their evaluation protocol takes the frame 25 steps
later in an expert demonstration of the same scene. A light scene has no stored demonstration in general (and no
two-cube demonstration exists at all), so ``make_goals.py`` runs the expert once per scene: the OGBench cube oracle
(``CubeMarkovOracle``, called as a pure function as in ``common.expert_action``) drives the scene to the end, and every
frame is stored with the stage of the handled cube, the gripper and cube positions and the handled-cube index.
``RolloutGoals.goal_for`` then works like ``adaptive_wm.goals.ExpertGoals``: same handled cube, same stage (or the
first later one), nearest expert step (gripper distance + cube distance), frame ``offset`` steps later.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADAPTIVE = ROOT / "model-adaptive-world-model"
CONTINUOUS = ROOT / "model-continuous-policy-network"
FAST = ROOT / "model-fast-leworld-model"
GOALS_DIR = HERE / "goals"
sys.path.insert(0, str(ADAPTIVE))
from adaptive_wm import paths  # noqa: E402

paths.add_paths(router=True)
import labels_v3 as lv  # noqa: E402
import rollout_loop as rl  # noqa: E402

st = rl.st
_ENVS: dict = {}


def _env(kind: str):
    if kind not in _ENVS:
        _ENVS[kind] = rl.make_env() if kind == "single" else st.make_env2()
    env = _ENVS[kind]
    env.reset(seed=0)
    return env


def first_state(episode: int) -> dict:
    return rl.load_episode(rl.DATASET, episode, 0, 0, with_pixels=False)


class LightSingle(rl.SingleCubeScene):
    def __init__(self, episodes: list[int]):
        rl.Scene.__init__(self, episodes, rl.DATASET)
        self.expert, self.data = [], first_state(episodes[0])
        self.expert_steps = 0
        self.env = _env("single")
        rl.set_state(self.env, self.data, 0)
        self.target_xyz = [float(v) for v in np.asarray(self.data["privileged_target_block_pos"][0]).reshape(-1)]


class LightTwo(rl.TwoCubeScene):
    def __init__(self, episodes: list[int]):
        rl.Scene.__init__(self, episodes, rl.DATASET)
        self.expert1 = self.expert2 = []
        self.e1, self.e2 = first_state(episodes[0]), first_state(episodes[1])
        self.expert_steps = 0
        self.env = _env("two")
        st.set_state2(self.env, self.e1, self.e2)
        self.target_xyz = [float(v) for v in np.asarray(self.e1["privileged_target_block_pos"][0]).reshape(-1)]


def make_scene(kind: str, episodes: list[int]):
    return LightSingle(episodes) if kind == "single" else LightTwo(episodes)


def state_entry(scene, obs) -> dict:
    """The fields of a loop entry that the stage function reads (same construction as ``adaptive_wm.loop``)."""
    return {**rl.strip_inputs(obs.rec), **scene.entry_extras(obs)}


class RolloutGoals:
    """Goal frames from the stored expert rollout of one scene (``goals/<scene id>.npz`` of ``make_goals.py``)."""

    description = "expert frame 25 steps ahead in an OGBench-oracle rollout of the same scene (same handled cube and stage)"

    def __init__(self, scene_id: str, offset: int = 25, goals_dir: Path = GOALS_DIR):
        z = np.load(goals_dir / f"{scene_id}.npz")
        self.frames, self.stages, self.k = z["frames"], z["stage"], z["k"]
        self.gripper, self.cube = z["gripper"], z["cube"]
        self.offset, self.last = int(offset), len(self.frames) - 1
        self.n_steps = int(z["n_steps"])
        self.scene_id = scene_id

    def match(self, entry: dict) -> tuple[int, int, str]:
        s = lv.global_stage(lv.measures(entry))
        k = int(entry.get("handled_cube") or 1)
        same = np.where((self.k == k) & (self.stages == s))[0]
        how = "same cube and stage"
        if len(same) == 0:
            later = np.where(((self.k == k) & (self.stages > s)) | (self.k > k))[0]
            if len(later) == 0:
                return self.last, int(self.stages[self.last]), "last expert step (beyond the expert path)"
            same, how = later[:1], "first later stage"
        g = np.asarray(entry["gripper"]["position_xyz"], float)
        c = np.asarray(entry["cube"]["position_xyz"], float)
        d = np.linalg.norm(self.gripper[same] - g, axis=1) + np.linalg.norm(self.cube[same] - c, axis=1)
        return int(same[int(np.argmin(d))]), int(s), how

    def goal_for(self, entry: dict) -> dict:
        m, s, how = self.match(entry)
        goal = min(m + self.offset, self.last)
        return {"frame": self.frames[goal], "goal_index": int(goal), "match_index": m, "stage": s, "goal_stage": int(self.stages[goal]),
                "how": how, "episode": self.scene_id, "offset": self.offset,
                "goal_gripper_xyz": [round(float(v), 4) for v in self.gripper[goal]], "goal_cube_xyz": [round(float(v), 4) for v in self.cube[goal]]}
