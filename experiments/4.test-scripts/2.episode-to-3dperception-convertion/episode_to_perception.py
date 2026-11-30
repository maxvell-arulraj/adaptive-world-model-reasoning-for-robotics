#!/usr/bin/env python
"""Convert one episode of a trajectory HDF5 dataset into a 3D "perception" JSON.

Purpose: mimic the output of a perception layer so that an LLM router can read
one state at a time and pick an action quickly. Every quantity therefore comes
with (a) the numeric value, (b) a short discrete ``state`` string, and (c) the
raw dataset fields it was computed from (``inputs``), for traceability.

CONVENTIONS (also written into the ``conventions`` block of every JSON)
----------------------------------------------------------------------
Units       metres and radians, no rounding.
World frame x and y span the table, z points up. Cube centre at rest: z ~ 0.02.
            All relative vectors are expressed in WORLD axes:
            ``delta = other_position - reference_position``.
            The expert ``action[0:3]`` is also a world-frame displacement.
Angles      wrapped to (-pi, pi]. ``yaw_rel = wrap(other_yaw - reference_yaw)``.
            ``yaw_rel_sym`` additionally wraps to (-pi/4, pi/4] because a cube
            has 4-fold symmetry: 90 degrees of rotation looks identical.
Directions  Where ``other`` lies as seen from ``reference`` (world axes):
            ``azimuth`` = angle of the horizontal offset from world +x toward +y,
            in (-pi, pi]; ``elevation`` = angle of the offset above the horizontal
            plane, in [-pi/2, pi/2]; ``direction_xy`` = nearest of the 8 world
            directions (+x, +x+y, +y, -x+y, -x, -x-y, -y, +x-y), ``centered`` when
            the horizontal distance is below ``direction_xy_centered``;
            ``direction_z`` = above / level / below (``level`` when |dz| is below
            ``direction_z_level``).
Quaternion  ``[w, x, y, z]`` (MuJoCo order); ``yaw = wrap(2 * atan2(z, w))``.
Gripper     Points straight down in every row of the dataset (wrist joint
            fixed at -pi/2 within ~5 degrees), so its orientation is fully
            described by ``proprio_effector_yaw``.
            ``closure`` (dataset field ``proprio_gripper_opening``) is 0 when
            fully open, ~0.56 when clamped on a cube face and ~0.38 when
            clamped across a cube diagonal.
            ``state``: open / closing / holding / released / closed_empty /
            opening. ``holding`` = fingers closed, a block within 2 cm, and
            contact > 0.5. ``released`` = same but the contact is gone (happens
            for several steps after the cube is placed, before the fingers
            open).
            ``command`` = ``control[-1] / 255``: 0 = open, 1 = close request.
            No force sensor exists in the dataset.
Timing      Row ``t`` holds the state at step ``t``; ``action[t]`` is the move
            the expert executed FROM that state (NaN on the last step);
            ``reward[t]`` / ``success[t]`` describe the state at ``t``.
Thresholds  See the ``THRESHOLDS`` dict below.
Camera      The ``camera`` block of the JSON is a pinhole model of the dataset
            frames (MuJoCo ``front_pixels`` camera, see ``CAMERA_FRONT_PIXELS``),
            so that 3D points can be projected onto the stored images:
            ``p_cam = xmat^T (p_world - position)``,
            ``u = cx + f * p_cam.x / -p_cam.z``, ``v = cy - f * p_cam.y / -p_cam.z``.
            Another camera can be supplied with ``--camera-json``.

Example
-------
python episode_to_perception.py \\
    --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 \\
    --episode-id 42 --start-step 0 --end-step 201
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

try:  # Registers extra HDF5 compression filters (needed for `pixels`).
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"

THRESHOLDS = {
    "contact_in_contact": 0.5,       # proprio_gripper_contact > this -> in contact
    "closure_closed": 0.35,          # closure >= this -> fingers closed on a cube (face grasp ~0.56, diagonal grasp ~0.38)
    "closure_vel_moving": 0.3,       # |closure velocity| > this -> closing / opening
    "closure_jitter": 0.05,          # closure below this -> "open" even if the velocity is high (finger jitter)
    "hold_distance": 0.02,           # block within this of the gripper tip -> can be held
    "gripper_height_at_table": 0.035,
    "gripper_height_low": 0.10,
    "cube_lifted": 0.03,             # block z above this -> lifted
    "rel_in_gripper": 0.02,          # cube-to-gripper distance
    "rel_above_xy": 0.02,            # horizontal distance for "above_*"
    "rel_near": 0.05,
    "at_target": 0.04,               # reproduces the dataset `success` flag (99.98 %)
    "cube_target_near": 0.10,
    "obstacle_touching": 0.03,
    "obstacle_near": 0.08,
    "yaw_aligned": 0.1,              # |yaw_rel_sym| below this -> aligned
    "direction_xy_centered": 0.01,   # horizontal distance below this -> direction_xy "centered"
    "direction_z_level": 0.01,       # |dz| below this -> direction_z "level"
    "action_move": 0.3,              # |action component| above this -> a move
    "action_gripper": 0.1,           # action[4] beyond +/- this -> close / open
}

CONVENTIONS = {
    "units": "metres, radians, no rounding",
    "world_frame": "x, y on the table, z up; cube centre at rest z ~ 0.02",
    "relative_vectors": "world axes: delta = other_position - reference_position",
    "angles": "wrapped to (-pi, pi]; yaw_rel = wrap(other_yaw - reference_yaw); "
              "yaw_rel_sym wrapped to (-pi/4, pi/4] (cube 4-fold symmetry)",
    "directions": "where `other` lies as seen from `reference`, world axes: azimuth = angle of the horizontal "
                  "offset from +x toward +y in (-pi, pi]; elevation = angle above the horizontal plane in "
                  "[-pi/2, pi/2]; direction_xy = nearest of 8 world directions or `centered` below "
                  "direction_xy_centered; direction_z = above / level / below (level when |dz| < direction_z_level)",
    "quaternion": "[w, x, y, z]; yaw = wrap(2 * atan2(z, w))",
    "gripper_orientation": "gripper always points down; orientation = yaw only",
    "gripper_closure": "0 = fully open, ~0.56 = clamped on a cube face, ~0.38 = clamped across a cube diagonal "
                       "(field proprio_gripper_opening)",
    "gripper_state": "holding = fingers closed AND a block within hold_distance AND contact > contact_in_contact; "
                     "released = same without contact (after placing, before the fingers open); "
                     "closing/opening need |closure velocity| > closure_vel_moving AND closure >= closure_jitter",
    "gripper_command": "control[-1] / 255; 0 = open, 1 = close request; no force sensor in the dataset",
    "timing": "row t = state at step t; action[t] = expert move executed from that state "
              "(NaN on the last step); success[t] describes state t",
    "camera": "see the top-level `camera` block: pinhole model of the stored frames, continuous pixel "
              "coordinates with u right and v down",
    "thresholds": THRESHOLDS,
}

BLOCK_RE = re.compile(r"^privileged_block_(\d+)_pos$")


# --------------------------------------------------------------------------- #
# Camera: pinhole model of the dataset frames (used by the web viewer)
# --------------------------------------------------------------------------- #
def camera_from_xyaxes(pos, xyaxes, fovy_deg: float, width: int, height: int, name: str) -> dict:
    """Camera block from a MuJoCo ``pos`` / ``xyaxes`` camera definition.

    Same orthonormalisation as MuJoCo: x normalised, z = x × y normalised, y = z × x.
    The columns of ``xmat_world_from_cam`` are the camera x (right), y (up) and
    z (backward) axes in world coordinates; the camera looks along -z.
    """
    x = np.asarray(xyaxes[:3], dtype=float)
    x = x / np.linalg.norm(x)
    z = np.cross(x, np.asarray(xyaxes[3:], dtype=float))
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    xmat = np.stack([x, y, z], axis=1)
    focal = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return {
        "name": name,
        "position_xyz": [float(v) for v in pos],
        "xmat_world_from_cam": xmat.tolist(),
        "fovy_deg": float(fovy_deg),
        "width": int(width),
        "height": int(height),
        "focal_px": focal,
        "principal_point": [width / 2, height / 2],
        "projection": "p_cam = xmat^T (p_world - position_xyz); u = cx + focal_px * p_cam.x / (-p_cam.z); "
                      "v = cy - focal_px * p_cam.y / (-p_cam.z); continuous pixel coordinates, u right, "
                      "v down, origin at the top-left corner of the image",
    }


# `front_pixels` camera of stable_worldmodel.envs.ogbench.cube_env.CubeEnv (pos / xyaxes copied from
# the env source, fovy = MuJoCo default 45 deg, 224 x 224 frames). Verified by re-rendering dataset
# frames from `qpos` (pixel-identical on static frames) and by projecting the cube centre onto the
# red cube of the stored frames (median error about 1 px).
CAMERA_FRONT_PIXELS = camera_from_xyaxes(
    pos=(1.053, -0.014, 0.639), xyaxes=(0.0, 1.0, 0.0, -0.628, 0.001, 0.778),
    fovy_deg=45.0, width=224, height=224, name="front_pixels")


def project_to_pixels(point_xyz, camera: dict = CAMERA_FRONT_PIXELS) -> tuple[float, float, float] | None:
    """Project a world point to ``(u, v, depth)`` image coordinates; ``None`` when behind the camera."""
    R = np.asarray(camera["xmat_world_from_cam"], dtype=float)
    p_cam = R.T @ (np.asarray(point_xyz, dtype=float) - np.asarray(camera["position_xyz"], dtype=float))
    depth = -p_cam[2]
    if depth <= 1e-9:
        return None
    cx, cy = camera["principal_point"]
    f = camera["focal_px"]
    return float(cx + f * p_cam[0] / depth), float(cy - f * p_cam[1] / depth), float(depth)


# --------------------------------------------------------------------------- #
# Pure maths (unit-tested)
# --------------------------------------------------------------------------- #
def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return math.pi if a == -math.pi else a


def wrap_symmetric(a: float, period: float = math.pi / 2) -> float:
    """Wrap an angle to (-period/2, period/2]; period pi/2 for a square cube."""
    half = period / 2
    a = (a + half) % period - half
    return half if a == -half else a


def yaw_from_quat_wxyz(q) -> float:
    """Yaw (rotation about z) of a [w, x, y, z] quaternion."""
    w, x, y, z = (float(v) for v in q)
    return wrap_angle(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


DIRECTIONS_XY = ("+x", "+x+y", "+y", "-x+y", "-x", "-x-y", "-y", "+x-y")


def direction_xy_state(delta) -> str:
    """Nearest of the 8 world directions of the horizontal offset; `centered` when (almost) none."""
    if math.hypot(delta[0], delta[1]) < THRESHOLDS["direction_xy_centered"]:
        return "centered"
    return DIRECTIONS_XY[int(round(math.atan2(delta[1], delta[0]) / (math.pi / 4))) % 8]


def direction_z_state(dz: float) -> str:
    if abs(dz) < THRESHOLDS["direction_z_level"]:
        return "level"
    return "above" if dz > 0 else "below"


def relative_pose(ref_pos, ref_yaw: float, other_pos, other_yaw: float | None) -> dict:
    """World-axis offset of `other` seen from `ref`: distances, direction and yaw offsets."""
    delta = [float(o) - float(r) for o, r in zip(other_pos, ref_pos)]
    distance_xy = math.hypot(delta[0], delta[1])
    out = {
        "delta_xyz": delta,
        "distance": math.sqrt(sum(d * d for d in delta)),
        "distance_xy": distance_xy,
        "dz": delta[2],
        "azimuth": wrap_angle(math.atan2(delta[1], delta[0])) if distance_xy > 0 else 0.0,
        "elevation": math.atan2(delta[2], distance_xy),
        "direction_xy": direction_xy_state(delta),
        "direction_z": direction_z_state(delta[2]),
    }
    if other_yaw is not None:
        rel = wrap_angle(float(other_yaw) - float(ref_yaw))
        out["yaw_rel"] = rel
        out["yaw_rel_sym"] = wrap_symmetric(rel)
    return out


def gripper_height_state(z: float) -> str:
    if z < THRESHOLDS["gripper_height_at_table"]:
        return "at_table"
    return "low" if z < THRESHOLDS["gripper_height_low"] else "high"


def block_height_state(z: float) -> str:
    return "on_table" if z < THRESHOLDS["cube_lifted"] else "lifted"


def yaw_alignment_state(yaw_rel_sym: float) -> str:
    return "aligned" if abs(yaw_rel_sym) < THRESHOLDS["yaw_aligned"] else "misaligned"


def cube_rel_gripper_state(distance: float, distance_xy: float, dz: float) -> str:
    """dz = cube_z - gripper_z, so a negative dz means the cube is below the gripper."""
    if distance < THRESHOLDS["rel_in_gripper"]:
        return "in_gripper"
    if distance_xy < THRESHOLDS["rel_above_xy"] and dz < 0:
        return "above_cube"
    return "near" if distance < THRESHOLDS["rel_near"] else "far"


def target_rel_gripper_state(distance: float, distance_xy: float) -> str:
    if distance_xy < THRESHOLDS["rel_above_xy"]:
        return "above_target"
    return "near" if distance < THRESHOLDS["rel_near"] else "far"


def target_rel_cube_state(distance: float) -> str:
    if distance <= THRESHOLDS["at_target"]:
        return "at_target"
    return "near" if distance < THRESHOLDS["cube_target_near"] else "far"


def obstacle_rel_gripper_state(distance: float) -> str:
    if distance < THRESHOLDS["obstacle_touching"]:
        return "touching"
    return "near" if distance < THRESHOLDS["obstacle_near"] else "far"


def gripper_state(closure: float, closure_vel: float, contact: float, nearest_block_distance: float | None) -> str:
    """open / closing / holding / released / closed_empty / opening.

    `holding` needs the contact signal: after the cube is placed, the squeeze is
    released (contact drops to 0) while the fingers are still closed around the
    cube for several steps; that situation is reported as `released`.
    While the fingers are essentially open (closure < closure_jitter) the expert
    jitters them; those velocity spikes are reported as `open`, which delays the
    first `closing` label of a real grasp by at most one step.
    """
    if closure < THRESHOLDS["closure_jitter"]:
        return "open"
    if closure_vel > THRESHOLDS["closure_vel_moving"]:
        return "closing"
    if closure_vel < -THRESHOLDS["closure_vel_moving"]:
        return "opening"
    if closure >= THRESHOLDS["closure_closed"]:
        near = nearest_block_distance is not None and nearest_block_distance < THRESHOLDS["hold_distance"]
        if not near:
            return "closed_empty"
        return "holding" if contact > THRESHOLDS["contact_in_contact"] else "released"
    return "open"


def action_state(action) -> dict:
    """Discrete reading of the expert action [dx, dy, dz, dyaw, gripper]."""
    a = [float(v) for v in action]
    if any(math.isnan(v) for v in a):
        return {"move": "none", "gripper": "none"}
    th = THRESHOLDS["action_move"]
    xy, dz, dyaw = math.hypot(a[0], a[1]), a[2], a[3]
    candidates = {"move_xy": xy, "move_up": max(dz, 0.0), "move_down": max(-dz, 0.0), "rotate": abs(dyaw)}
    move, mag = max(candidates.items(), key=lambda kv: kv[1])
    g = a[4]
    gripper = "close" if g > THRESHOLDS["action_gripper"] else "open" if g < -THRESHOLDS["action_gripper"] else "neutral"
    return {"move": move if mag > th else "hold_position", "gripper": gripper}


# --------------------------------------------------------------------------- #
# Per-step assembly
# --------------------------------------------------------------------------- #
def _f(x) -> float:
    return float(np.asarray(x).reshape(-1)[0])


def _list(x) -> list:
    return [float(v) for v in np.asarray(x).reshape(-1)]


def discover_blocks(field_names) -> list[int]:
    """Block indices k for which `privileged_block_k_pos` exists."""
    return sorted(int(m.group(1)) for n in field_names if (m := BLOCK_RE.match(n)))


def build_state(row: dict, block_ids: list[int]) -> dict:
    """Build the perception dict of one step from a dict {field_name: value}."""
    g_pos, g_yaw = _list(row["proprio_effector_pos"]), _f(row["proprio_effector_yaw"])
    closure, vel = _f(row["proprio_gripper_opening"]), _f(row["proprio_gripper_vel"])
    contact = _f(row["proprio_gripper_contact"])
    control = _list(row["control"]) if "control" in row else None

    # Blocks: position / yaw of every cube and its offset from the gripper.
    blocks = {}
    for k in block_ids:
        pos, yaw = _list(row[f"privileged_block_{k}_pos"]), _f(row[f"privileged_block_{k}_yaw"])
        blocks[k] = {"pos": pos, "yaw": yaw, "quat": _list(row.get(f"privileged_block_{k}_quat", [])) or None,
                     "rel": relative_pose(g_pos, g_yaw, pos, yaw)}
    target_block = int(_f(row["privileged_target_block"])) if "privileged_target_block" in row else (block_ids[0] if block_ids else None)
    nearest = min(((b["rel"]["distance"], k) for k, b in blocks.items()), default=None)

    g_state = gripper_state(closure, vel, contact, nearest[0] if nearest else None)
    gripper = {
        "position_xyz": g_pos, "yaw": g_yaw,
        "height_state": gripper_height_state(g_pos[2]),
        "state": g_state,
        "held_block": nearest[1] if g_state == "holding" else None,
        "closure": closure, "closure_velocity": vel,
        "command": control[-1] / 255.0 if control else None,
        "contact_raw": contact, "in_contact": bool(contact > THRESHOLDS["contact_in_contact"]),
        "inputs": {"proprio_effector_pos": g_pos, "proprio_effector_yaw": g_yaw,
                   "proprio_gripper_opening": closure, "proprio_gripper_vel": vel,
                   "proprio_gripper_contact": contact, "control": control},
    }

    out = {"gripper": gripper}
    if target_block is not None and target_block in blocks:
        b = blocks[target_block]
        rel = b["rel"]
        out["cube"] = {"block_id": target_block, "position_xyz": b["pos"], "yaw": b["yaw"], "quat_wxyz": b["quat"],
                       "state": block_height_state(b["pos"][2]),
                       "inputs": {f"privileged_block_{target_block}_pos": b["pos"],
                                  f"privileged_block_{target_block}_yaw": b["yaw"],
                                  f"privileged_block_{target_block}_quat": b["quat"],
                                  "privileged_target_block": target_block}}
        out["cube_rel_gripper"] = {**rel,
                                   "state": cube_rel_gripper_state(rel["distance"], rel["distance_xy"], rel["dz"]),
                                   "yaw_state": yaw_alignment_state(rel["yaw_rel_sym"]),
                                   "inputs": {f"privileged_block_{target_block}_pos": b["pos"],
                                              f"privileged_block_{target_block}_yaw": b["yaw"],
                                              "proprio_effector_pos": g_pos, "proprio_effector_yaw": g_yaw}}
    if "privileged_target_block_pos" in row:
        t_pos = _list(row["privileged_target_block_pos"])
        t_yaw = _f(row["privileged_target_block_yaw"]) if "privileged_target_block_yaw" in row else None
        t_inputs = {"privileged_target_block_pos": t_pos, "privileged_target_block_yaw": t_yaw}
        out["target"] = {"position_xyz": t_pos, "yaw": t_yaw, "inputs": t_inputs}
        rel = relative_pose(g_pos, g_yaw, t_pos, t_yaw)
        out["target_rel_gripper"] = {**rel, "state": target_rel_gripper_state(rel["distance"], rel["distance_xy"]),
                                     **({"yaw_state": yaw_alignment_state(rel["yaw_rel_sym"])} if t_yaw is not None else {}),
                                     "inputs": {**t_inputs, "proprio_effector_pos": g_pos, "proprio_effector_yaw": g_yaw}}
        if "cube" in out:
            b = blocks[target_block]
            rel = relative_pose(b["pos"], b["yaw"], t_pos, t_yaw)
            out["target_rel_cube"] = {**rel, "state": target_rel_cube_state(rel["distance"]),
                                      "at_target": bool(rel["distance"] <= THRESHOLDS["at_target"]),
                                      **({"yaw_state": yaw_alignment_state(rel["yaw_rel_sym"])} if t_yaw is not None else {}),
                                      "inputs": {**t_inputs, f"privileged_block_{target_block}_pos": b["pos"],
                                                 f"privileged_block_{target_block}_yaw": b["yaw"]}}
    out["obstacles"] = [
        {"block_id": k, "position_xyz": b["pos"], "yaw": b["yaw"], "height_state": block_height_state(b["pos"][2]),
         "rel_gripper": {**b["rel"], "state": obstacle_rel_gripper_state(b["rel"]["distance"]),
                         "yaw_state": yaw_alignment_state(b["rel"]["yaw_rel_sym"])},
         "inputs": {f"privileged_block_{k}_pos": b["pos"], f"privileged_block_{k}_yaw": b["yaw"],
                    "proprio_effector_pos": g_pos, "proprio_effector_yaw": g_yaw}}
        for k, b in blocks.items() if k != target_block]
    if "action" in row:
        act = _list(row["action"])
        out["expert_action"] = {"values": [None if math.isnan(v) else v for v in act],
                                "meaning": "[dx, dy, dz, dyaw, gripper(+close/-open)] world frame",
                                **action_state(act), "inputs": {"action": [None if math.isnan(v) else v for v in act]}}
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, type=Path, help="Local .h5/.hdf5 file.")
    p.add_argument("--episode-id", required=True, type=int, help="Episode index to convert.")
    p.add_argument("--start-step", type=int, default=0, help="First step, inclusive (default: 0).")
    p.add_argument("--end-step", type=int, default=None, help="Last step, exclusive (default: episode length).")
    p.add_argument("--image-size", type=int, default=0, help="Resize saved frames to this size; 0 keeps native (default).")
    p.add_argument("--no-images", action="store_true", help="Skip saving frames.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root (default: outputs/ next to the script).")
    p.add_argument("--camera-json", type=Path, default=None,
                   help="JSON file with a camera block (same keys as CAMERA_FRONT_PIXELS) for datasets "
                        "rendered with another camera (default: the front_pixels camera).")
    return p.parse_args()


def main() -> None:
    import h5py
    from PIL import Image

    args = parse_args()
    if not args.dataset.is_file():
        sys.exit(f"Dataset not found: {args.dataset}")
    camera = CAMERA_FRONT_PIXELS
    if args.camera_json is not None:
        camera = json.loads(args.camera_json.read_text(encoding="utf-8"))
        missing = {"position_xyz", "xmat_world_from_cam", "focal_px", "principal_point", "width", "height"} - set(camera)
        if missing:
            sys.exit(f"--camera-json is missing keys: {sorted(missing)}")
    with h5py.File(args.dataset, "r") as f:
        offsets, lengths = f["ep_offset"][:], f["ep_len"][:]
        if not 0 <= args.episode_id < len(offsets):
            sys.exit(f"--episode-id must be in [0, {len(offsets) - 1}]")
        off, ln = int(offsets[args.episode_id]), int(lengths[args.episode_id])
        s = args.start_step
        e = ln if args.end_step is None else min(args.end_step, ln)
        if not 0 <= s < e:
            sys.exit(f"Invalid step window [{s}, {e}) for an episode of length {ln}")
        rows = slice(off + s, off + e)

        names = [n for n in f.keys() if isinstance(f[n], h5py.Dataset)]
        block_ids = discover_blocks(names)
        skip = {"pixels", "ep_len", "ep_offset"}
        data = {n: f[n][rows] for n in names if n not in skip and f[n].shape[0] == f["ep_idx"].shape[0]}
        pixels = None if args.no_images or "pixels" not in f else f["pixels"][rows]

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{stamp}_episode-{args.episode_id}_steps-{s}-{e}"
    out_dir = args.output_dir / args.dataset.stem / run_name
    img_dir = out_dir / "images"
    (img_dir if pixels is not None else out_dir).mkdir(parents=True, exist_ok=True)

    states = []
    for i, t in enumerate(range(s, e)):
        row = {n: v[i] for n, v in data.items()}
        st = {"step": t, "row": off + t, "time": _f(row["time"]) if "time" in row else None,
              "success": bool(row["success"]) if "success" in row else None,
              "reward": (None if math.isnan(_f(row["reward"])) else _f(row["reward"])) if "reward" in row else None}
        if pixels is not None:
            img = pixels[i][..., 0] if pixels[i].shape[-1] == 1 else pixels[i]
            im = Image.fromarray(img)
            if args.image_size:
                im = im.resize((args.image_size, args.image_size), Image.BILINEAR)
            path = img_dir / f"step_{t:04d}.png"
            im.save(path)
            st["image"] = path.relative_to(out_dir).as_posix()
            st["image_uri"] = path.resolve().as_uri()
        st.update(build_state(row, block_ids))
        states.append(st)

    doc = {
        "dataset": args.dataset.name, "dataset_path": str(args.dataset.resolve()),
        "episode": args.episode_id, "episode_length": ln, "rows": [off, off + ln - 1],
        "steps": [s, e], "generated": stamp, "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
        "blocks": block_ids, "camera": camera, "conventions": CONVENTIONS,
        "state_vocabulary": {
            "gripper.state": ["open", "closing", "holding", "released", "closed_empty", "opening"],
            "gripper.height_state": ["at_table", "low", "high"],
            "cube.state": ["on_table", "lifted"],
            "cube_rel_gripper.state": ["in_gripper", "above_cube", "near", "far"],
            "target_rel_gripper.state": ["above_target", "near", "far"],
            "target_rel_cube.state": ["at_target", "near", "far"],
            "obstacles[].rel_gripper.state": ["touching", "near", "far"],
            "*.yaw_state": ["aligned", "misaligned"],
            "*.direction_xy": [*DIRECTIONS_XY, "centered"],
            "*.direction_z": ["above", "level", "below"],
            "expert_action.move": ["move_xy", "move_up", "move_down", "rotate", "hold_position", "none"],
            "expert_action.gripper": ["close", "open", "neutral", "none"],
        },
        "states": states,
    }
    json_path = out_dir / f"{run_name}.json"
    json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"{len(states)} states written to: {json_path}")


if __name__ == "__main__":
    main()
