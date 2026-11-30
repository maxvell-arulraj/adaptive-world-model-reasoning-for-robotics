#!/usr/bin/env python3
"""Step 1 of the closed-loop test: the OGBench simulator against the dataset, without the router.

Cycle 1 of one episode of cube_single_expert.h5 (episode 42 by default, the steps in scope of the test 8 records):

1. Reset: the simulator is set to the stored MuJoCo state of step 0 (qpos, qvel, actuator targets, target
   position) and its named observation is compared with the dataset row.
2. Replay: the expert actions of the cycle are applied one by one and, after each, the simulator state is
   compared with the next dataset row (effector, cube, finger opening, contact). Twice: a free replay, where
   differences accumulate, and a one-step replay, where every step starts from the stored state.
3. Calibration: from the state of step 0, constant actions are applied along each axis for several steps and the
   realized displacement per step is measured (an action of 1 asks for a 5 cm target offset that the arm does not
   reach in one control step); the fingers are then closed and opened to count their steps.
4. Rendering: the frame rendered from stored states with the front_pixels camera is compared with the stored
   frames, for the visualisation settings of the env; the frames are saved in a folder next to the log.

    MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/check_simulator.py    (from the test 9 folder)

Writes check_simulator_<timestamp>.log and the frames in check_simulator_<timestamp>/.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")   # headless rendering through EGL (NVIDIA driver), set before mujoco loads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]                       # workspace root: experiments/<exp>/tests/<test>/<setup> -> 5 levels up
sys.path.insert(0, str(ROOT / "experiments" / "4.test-scripts" / "2.episode-to-3dperception-convertion"))
from episode_to_perception import build_state  # noqa: E402

DATASET = Path(os.environ.get("STABLEWM_HOME", ROOT / "datasets" / "stablewm-data")) / "datasets" / "ogbench" / "cube_single_expert.h5"
RECORDS = HERE.parents[1] / "8.test_episode_replay" / "episode-42_steps.json"
FIELDS = ["qpos", "qvel", "action", "control", "time", "success",
          "proprio_effector_pos", "proprio_effector_yaw", "proprio_gripper_opening", "proprio_gripper_vel",
          "proprio_gripper_contact", "privileged_block_0_pos", "privileged_block_0_quat", "privileged_block_0_yaw",
          "privileged_target_block", "privileged_target_block_pos", "privileged_target_block_yaw"]
WORKSPACE = {"x": (0.25, 0.60), "y": (-0.35, 0.35), "z": (0.02, 0.35)}   # ManipSpaceEnv._workspace_bounds


# ---------------------------------------------------------------------------------------------
# Dataset and simulator access (shared with the closed-loop script)
# ---------------------------------------------------------------------------------------------
def load_episode(path: Path, episode: int, first: int, last: int | None, with_pixels: bool = True) -> dict:
    """Fields of one episode, rows first..last inclusive (last defaults to the end of the episode)."""
    import h5py
    import hdf5plugin  # noqa: F401  (registers the filters of the compressed frames)

    with h5py.File(path, "r") as f:
        off, ln = int(f["ep_offset"][episode]), int(f["ep_len"][episode])
        last = ln - 1 if last is None else min(last, ln - 1)
        rows = slice(off + first, off + last + 1)
        data = {n: f[n][rows] for n in FIELDS}
        data["pixels"] = f["pixels"][rows] if with_pixels and "pixels" in f else None
    data["episode"], data["first_step"], data["last_step"], data["episode_length"] = episode, first, last, ln
    return data


def make_env(ob_type: str = "pixels", visualize_info: bool = False, pixel_transparent_arm: bool = False):
    """The single-cube env in data-collection mode (one target block), 224 x 224 frames, no self-reset at the goal.

    The defaults reproduce the dataset frames: pixel mode colours the gripper purple, the arm stays opaque and
    no target marker or success colour is drawn (visualize_info off). The dynamics do not depend on these flags.
    """
    from ogbench.manipspace.envs.cube_env import CubeEnv

    env = CubeEnv(env_type="single", mode="data_collection", ob_type=ob_type, terminate_at_goal=False,
                  visualize_info=visualize_info, pixel_transparent_arm=pixel_transparent_arm, width=224, height=224)
    env.reset(seed=0)
    return env


def set_state(env, data: dict, t: int) -> None:
    """Put the simulator in the stored state of row t: joint state, actuator targets, target marker, success flag."""
    import mujoco

    env._data.qpos[:] = data["qpos"][t]
    env._data.qvel[:] = data["qvel"][t]
    env._data.ctrl[:] = data["control"][t]
    tid = env._cube_target_mocap_ids[0]
    yaw = float(np.asarray(data["privileged_target_block_yaw"][t]).reshape(-1)[0])
    env._data.mocap_pos[tid] = data["privileged_target_block_pos"][t]
    env._data.mocap_quat[tid] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    env._target_block = int(data["privileged_target_block"][t])
    mujoco.mj_forward(env._model, env._data)
    env.pre_step()      # previous state and observation = this state
    env.post_step()     # success flag, colours of the cube and of the target marker
    mujoco.mj_forward(env._model, env._data)


def sim_row(env) -> dict:
    """Named observation of the simulator with the dataset field names (proprio/effector_pos -> proprio_effector_pos)."""
    return {k.replace("/", "_"): v for k, v in env.compute_ob_info().items()}


def dataset_row(data: dict, t: int) -> dict:
    return {n: data[n][t] for n in FIELDS}


def errors(row: dict, data: dict, t: int) -> dict:
    """Differences between a simulator row and dataset row t: positions in mm, opening and contact as is."""
    return {
        "effector_mm": 1000 * float(np.linalg.norm(np.asarray(row["proprio_effector_pos"]) - data["proprio_effector_pos"][t])),
        "cube_mm": 1000 * float(np.linalg.norm(np.asarray(row["privileged_block_0_pos"]) - data["privileged_block_0_pos"][t])),
        "opening": abs(float(np.asarray(row["proprio_gripper_opening"]).reshape(-1)[0]) - float(np.asarray(data["proprio_gripper_opening"][t]).reshape(-1)[0])),
        "contact": abs(float(np.asarray(row["proprio_gripper_contact"]).reshape(-1)[0]) - float(np.asarray(data["proprio_gripper_contact"][t]).reshape(-1)[0])),
        "qpos_max": float(np.max(np.abs(np.asarray(row["qpos"]) - data["qpos"][t]))),
    }


def fmt(e: dict) -> str:
    return (f"effector {e['effector_mm']:6.2f} mm  cube {e['cube_mm']:6.2f} mm  opening {e['opening']:.3f}  "
            f"contact {e['contact']:.3f}  max|dqpos| {e['qpos_max']:.4f}")


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------
def check_reset(env, data, log) -> None:
    log("\n=== 1. reset to the stored state of step 0 ===")
    set_state(env, data, 0)
    row = sim_row(env)
    log("  " + fmt(errors(row, data, 0)))
    state = build_state(row, [0])
    ref = build_state(dataset_row(data, 0), [0])
    same = {k: state[k] == ref[k] for k in ("gripper", "cube", "cube_rel_gripper", "target_rel_gripper", "target_rel_cube")}
    log(f"  perception dict from the simulator equal to the one from the dataset row, per section: {same}")
    g = state["gripper"]
    log(f"  gripper at {np.round(g['position_xyz'], 4).tolist()} m, closure {g['closure']:.3f}, command {g['command']}, "
        f"contact {g['contact_raw']:.3f}; cube at {np.round(state['cube']['position_xyz'], 4).tolist()}; "
        f"target at {np.round(state['target']['position_xyz'], 4).tolist()}; success flag {env._success}")


def check_replay(env, data, log, free: bool) -> list[dict]:
    n = len(data["action"]) - 1
    log(f"\n=== 2. {'free' if free else 'one-step'} replay of the {n} expert actions ===")
    set_state(env, data, 0)
    rows, t_sim = [], 0.0
    for t in range(n):
        if not free:
            set_state(env, data, t)
        t0 = time.perf_counter()
        env.step(data["action"][t])
        t_sim += time.perf_counter() - t0
        e = errors(sim_row(env), data, t + 1)
        e["step"] = t + 1
        rows.append(e)
    worst = max(rows, key=lambda e: max(e["effector_mm"], e["cube_mm"]))
    first_bad = next((e["step"] for e in rows if max(e["effector_mm"], e["cube_mm"]) > 1.0), None)
    log(f"  simulator time {1000 * t_sim / n:.2f} ms per step")
    log(f"  effector error mm: mean {np.mean([e['effector_mm'] for e in rows]):.3f} max {max(e['effector_mm'] for e in rows):.3f}; "
        f"cube error mm: mean {np.mean([e['cube_mm'] for e in rows]):.3f} max {max(e['cube_mm'] for e in rows):.3f}; "
        f"opening max {max(e['opening'] for e in rows):.4f}; contact max {max(e['contact'] for e in rows):.3f}")
    log(f"  worst step {worst['step']}: {fmt(worst)}; first step with an error above 1 mm: {first_bad}")
    log("  per step (every 5th and the last):")
    for e in rows:
        if e["step"] % 5 == 0 or e["step"] == n:
            log(f"    step {e['step']:>3}: {fmt(e)}")
    return rows


def check_calibration(env, data, log) -> dict:
    log("\n=== 3. calibration: realized displacement per step for a constant action, from the state of step 0 ===")
    set_state(env, data, 0)
    p0 = np.asarray(sim_row(env)["proprio_effector_pos"], dtype=float)
    log(f"  start: gripper at {np.round(p0, 4).tolist()} m; workspace bounds {WORKSPACE} (a target beyond a bound is clipped)")
    out = {"start_xyz": p0.tolist(), "moves": [], "fingers": []}
    n_steps = 6
    log(f"  per-step displacement along the commanded direction, cm, {n_steps} consecutive steps; then the total and the drift on the other axes")
    for ax_i, ax in enumerate("XYZ"):
        for sign in (1, -1):
            for mag in (1.0, 0.5, 0.25):
                set_state(env, data, 0)
                prev = p0.copy()
                a = np.zeros(5)
                a[ax_i] = sign * mag
                disp = []
                for _ in range(n_steps):
                    env.step(a)
                    p = np.asarray(sim_row(env)["proprio_effector_pos"], dtype=float)
                    disp.append(100 * (p - prev)[ax_i] * sign)
                    prev = p
                total = 100 * (p - p0)[ax_i] * sign
                drift = [round(100 * v, 2) for i, v in enumerate(p - p0) if i != ax_i]
                out["moves"].append({"axis": ax, "sign": sign, "magnitude": mag, "per_step_cm": [round(d, 3) for d in disp],
                                     "total_cm": round(total, 3), "drift_cm": drift})
                log(f"    {'+' if sign > 0 else '-'}{ax} x {mag:<4}: " + " ".join(f"{d:5.2f}" for d in disp)
                    + f" | total {total:5.2f} cm, drift {drift}")
    log("  fingers: opening (0 open .. 1 shut) and contact per step, from the open fingers of step 0, for a constant gripper action")
    for mag, n_f in ((1.0, 12), (0.5, 12), (-1.0, 12)):
        set_state(env, data, 0)
        a = np.zeros(5)
        if mag < 0:   # open from shut: close first
            for _ in range(12):
                env.step(np.array([0, 0, 0, 0, 1.0]))
        a[4] = mag
        trace = []
        for _ in range(n_f):
            env.step(a)
            r = sim_row(env)
            trace.append((round(float(np.asarray(r["proprio_gripper_opening"]).reshape(-1)[0]), 3),
                          round(float(np.asarray(r["proprio_gripper_contact"]).reshape(-1)[0]), 2)))
        out["fingers"].append({"action": mag, "opening_per_step": [o for o, _ in trace], "contact_per_step": [c for _, c in trace]})
        log(f"    gripper {mag:+.1f}{' after a close' if mag < 0 else ''}: opening " + " ".join(f"{o:.2f}" for o, _ in trace))
    return out


def check_render(data, log, out_dir: Path) -> None:
    from PIL import Image

    log("\n=== 4. rendering with the front_pixels camera against the stored frames ===")
    if data["pixels"] is None:
        log("  no pixels in the dataset, skipped")
        return
    out_dir.mkdir(exist_ok=True)
    steps = sorted({0, len(data["action"]) // 3, 2 * len(data["action"]) // 3, len(data["action"]) - 1})
    for t in steps:
        Image.fromarray(data["pixels"][t]).save(out_dir / f"dataset_step_{data['first_step'] + t:04d}.png")
    best = None
    settings = [("pixels", vis, tr) for vis in (False, True) for tr in (False, True)] + [("states", False, False), ("states", True, False)]
    for ob_type, vis, transparent in settings:
        env = make_env(ob_type=ob_type, visualize_info=vis, pixel_transparent_arm=transparent)
        tag = f"{ob_type}_info-{int(vis)}_transparent-{int(transparent)}"
        diffs = []
        for t in steps:
            set_state(env, data, t)
            img = env.render(camera="front_pixels")
            Image.fromarray(img).save(out_dir / f"sim_step_{data['first_step'] + t:04d}_{tag}.png")
            d = np.abs(img.astype(int) - data["pixels"][t].astype(int))
            diffs.append((t, float(d.mean()), float((d.max(axis=2) > 16).mean())))
        mean = np.mean([m for _, m, _ in diffs])
        log(f"  ob_type={ob_type} visualize_info={vis} pixel_transparent_arm={transparent}: mean abs difference {mean:.2f} / 255; per step "
            + ", ".join(f"step {t}: {m:.2f} ({100 * f:.1f} % of pixels differ by more than 16)" for t, m, f in diffs))
        if best is None or mean < best[0]:
            best = (mean, ob_type, vis, transparent)
    log(f"  closest settings: ob_type={best[1]} visualize_info={best[2]} pixel_transparent_arm={best[3]} (mean abs difference {best[0]:.2f}); frames in {out_dir.name}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--episode", type=int, default=42)
    parser.add_argument("--records", type=Path, default=RECORDS, help="test 8 records of the episode: the steps in scope give the cycle")
    parser.add_argument("--last-step", type=int, default=None, help="override the last step of the cycle")
    args = parser.parse_args()

    if not args.dataset.is_file():
        sys.exit(f"dataset not found: {args.dataset}")
    last = args.last_step
    if last is None:
        recs = json.loads(args.records.read_text())["records"]
        last = max(r["step"] for r in recs if r["in_scope"])
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = HERE / f"check_simulator_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"Simulator check, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"dataset {args.dataset}; episode {args.episode}, steps 0 to {last} (cycle 1 as recorded by test 8)")
    data = load_episode(args.dataset, args.episode, 0, last)
    import mujoco
    import ogbench
    log(f"ogbench {__import__('importlib.metadata').metadata.version('ogbench')}, mujoco {mujoco.__version__}, MUJOCO_GL={os.environ.get('MUJOCO_GL')}")
    t0 = time.perf_counter()
    env = make_env()
    log(f"env built in {time.perf_counter() - t0:.1f} s; qpos size {env._data.qpos.size}, qvel size {env._data.qvel.size}, ctrl size {env._data.ctrl.size}")

    check_reset(env, data, log)
    check_replay(env, data, log, free=True)
    check_replay(env, data, log, free=False)
    calibration = check_calibration(env, data, log)
    check_render(data, log, HERE / f"check_simulator_{stamp}")
    (HERE / f"check_simulator_{stamp}_calibration.json").write_text(json.dumps(calibration, indent=1))
    log(f"\nlog: {log_path.name}; calibration: check_simulator_{stamp}_calibration.json")
    log_file.close()


if __name__ == "__main__":
    main()
