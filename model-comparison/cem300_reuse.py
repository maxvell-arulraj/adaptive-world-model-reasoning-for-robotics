#!/usr/bin/env python3
"""CEM 300 rerun, replay part: reuse the world-model results of replay tasks that did not change.

The adaptive reasoning system's runs with CEM 300 (``cem300/runs/adaptive``) are identical to the design v3 runs (CEM 900,
``runs/adaptive``) up to the first hand-over: nothing before it depends on the planner. So many replay tasks built from
them (``cem300/replay``, ``REPLAY_DIR``) are the same tasks as in ``replay/``. A task counts as unchanged when it has
the same id, the same logged actions (prefix and segment) and the same physics state at its start and at its goal.

For an unchanged task: the stored frames of the old task file are copied over the new one (so the reused results
were planned toward exactly these frames; the renderer is not bit-exact), the frame md5 of ``tasks.json`` is set to the
old one, and the LeWM and fast LeWM result files (+ frames) of ``replay/runs`` are copied to ``cem300/replay/runs``.
``replay_eval.py`` then skips them and runs the changed tasks only. The adaptive reasoning system's own timing of a task always
comes from the new run (``tasks.json``, ``integrated``).

    REPLAY_DIR=cem300/replay <test 9 venv>/bin/python cem300_reuse.py
"""
from __future__ import annotations

import json
import shutil

import numpy as np

import replay_lib as rp

OLD = rp.light.HERE / "replay"
LANES = ("lewm", "fast_lewm")


def main() -> None:
    if rp.REPLAY_DIR == OLD:
        raise SystemExit("REPLAY_DIR must point to the new replay folder (cem300/replay), not replay/")
    old = {t["id"]: t for t in json.loads((OLD / "tasks.json").read_text())["tasks"]}
    index = rp.load_index()
    same, changed = [], []
    for t in index["tasks"]:
        if t["excluded"]:
            continue
        o = old.get(t["id"])
        if o is None or o["excluded"]:
            changed.append(t["id"])
            continue
        zn, zo = np.load(rp.task_path(t["id"])), np.load(OLD / "tasks" / rp.task_path(t["id"]).name)
        keys = ["prefix_actions", "segment_actions"] + [f"{w}_{k}" for w in ("start", "goal") for k in rp.STATE_FIELDS]
        if all(zn[k].shape == zo[k].shape and np.array_equal(zn[k], zo[k]) for k in keys):
            same.append(t["id"])
        else:
            changed.append(t["id"])
    for tid in same:
        stem = rp.task_path(tid).stem
        shutil.copy2(OLD / "tasks" / f"{stem}.npz", rp.task_path(tid))
        t = next(x for x in index["tasks"] if x["id"] == tid)
        t["start_frame_md5"], t["goal_frame_md5"] = old[tid]["start_frame_md5"], old[tid]["goal_frame_md5"]
        t["reused_from"] = "replay"
        for lane in LANES:
            src = OLD / "runs" / lane
            dst = rp.REPLAY_DIR / "runs" / lane
            (dst / "frames").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / f"{stem}.json", dst / f"{stem}.json")
            shutil.copy2(src / "frames" / f"{stem}.npz", dst / "frames" / f"{stem}.npz")
    rp.TASKS_INDEX.write_text(json.dumps(index, indent=1))
    report = {"unchanged": same, "changed": changed}
    (rp.REPLAY_DIR / "validation").mkdir(exist_ok=True)
    (rp.REPLAY_DIR / "validation" / "reuse.json").write_text(json.dumps(report, indent=1))
    print(f"{len(same)} unchanged tasks (results reused), {len(changed)} changed or new tasks (to run)")


if __name__ == "__main__":
    main()
