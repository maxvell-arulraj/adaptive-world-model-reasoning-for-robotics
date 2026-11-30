"""Goal images for the world-model branch.

LeWM plans toward a goal **image**. Its own evaluation (``original-lewm/config/eval/cube.yaml``) starts from a state of
an expert episode of ``cube_single_expert.h5`` and uses the frame ``goal_offset_steps = 25`` steps later in the same
episode as the goal. The loop of the adaptive reasoning system keeps that protocol and anchors it to the current state:

``ExpertGoals`` holds the frames of cycle 1 of the scene's own dataset episode (the in-scope steps of the stage 8
records: approach, grasp, lift, carry, place, release; the single-cube closed loop starts from the first state of that
episode, so the expert path is a demonstration of the same scene). For a visited state it

1. computes the task stage of the handled cube (``labels_v3.global_stage``, the stage function of the labels);
2. takes the expert steps of the same stage (or, when the expert never shows that stage, the first expert step of a
   later stage) and among them the step nearest to the current state (gripper distance plus cube distance, metres);
3. returns the expert frame ``offset`` steps after that match (capped at the last in-scope step) as the goal.

Only the stored demonstration is read (no look-ahead of the running simulator). The limitation is plain: when the
cube has been pushed away from where the expert found it, the goal frame still shows the expert's cube position.
Two-cube scenes have no such demonstration (and the LeWM checkpoint is single-cube), so they are refused.
"""
from __future__ import annotations

import numpy as np

from . import paths


class ExpertGoals:
    def __init__(self, episode: int, offset: int = 25, dataset=paths.DATASET):
        paths.add_paths(router=True)
        import check_simulator as cs
        import labels_v3 as lv
        import rollout_loop as rl

        self.lv = lv
        self.episode, self.offset = int(episode), int(offset)
        records = rl.expert_cycle(self.episode)
        self.last = max(r["step"] for r in records)
        data = cs.load_episode(dataset, self.episode, 0, self.last, with_pixels=True)
        self.frames = np.asarray(data["pixels"])
        self.stages, self.gripper, self.cube = [], [], []
        for t in range(self.last + 1):
            state = rl.build_state(cs.dataset_row(data, t), [0])
            m = lv.measures(state)
            self.stages.append(lv.global_stage(m))
            self.gripper.append(np.asarray(state["gripper"]["position_xyz"], float))
            self.cube.append(np.asarray(state["cube"]["position_xyz"], float))
        self.stages = np.asarray(self.stages)
        self.gripper, self.cube = np.stack(self.gripper), np.stack(self.cube)

    def match(self, entry: dict) -> tuple[int, int, str]:
        """(expert step matched to the visited state, its stage, how it was chosen)."""
        m = self.lv.measures(entry)
        s = self.lv.global_stage(m)
        same = np.where(self.stages == s)[0]
        how = "same stage"
        if len(same) == 0:
            later = np.where(self.stages > s)[0]
            if len(later) == 0:
                return self.last, int(self.stages[self.last]), "last expert step (stage beyond the expert path)"
            same = later[:1]
            how = "first later stage"
        g = np.asarray(entry["gripper"]["position_xyz"], float)
        c = np.asarray(entry["cube"]["position_xyz"], float)
        d = np.linalg.norm(self.gripper[same] - g, axis=1) + np.linalg.norm(self.cube[same] - c, axis=1)
        k = int(same[int(np.argmin(d))])
        return k, s, how

    def goal_for(self, entry: dict) -> dict:
        k, s, how = self.match(entry)
        goal = min(k + self.offset, self.last)
        return {"frame": self.frames[goal], "goal_index": int(goal), "match_index": k, "stage": int(s), "goal_stage": int(self.stages[goal]),
                "how": how, "episode": self.episode, "offset": self.offset,
                "goal_gripper_xyz": [round(float(v), 4) for v in self.gripper[goal]], "goal_cube_xyz": [round(float(v), 4) for v in self.cube[goal]]}
