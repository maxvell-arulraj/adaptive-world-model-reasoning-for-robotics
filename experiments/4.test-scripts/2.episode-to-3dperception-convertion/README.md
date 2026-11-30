# Episode → 3D perception conversion

`episode_to_perception.py` turns one episode of a trajectory HDF5 dataset into a JSON
file that mimics the output of a perception layer: one entry per step, each with numeric
values, a short discrete `state` string for fast LLM decisions, and the raw dataset
fields it was computed from (`inputs`).

All conventions (frames, quaternion order, angle wrapping, timing, thresholds) are
documented in the script docstring and copied into the `conventions` block of every JSON.

## Requirements

`h5py`, `hdf5plugin`, `numpy`, `Pillow`, e.g. the LeWM / Fast-LeWM venv.

## Usage

```bash
# Command Breakdown:
# export STABLEWM_HOME=$PWD/datasets/stablewm-data -> (from the repository root) the data folder that holds the OGBench
#                                                     dataset (see the root README); skip it when already set
# python .../episode_to_perception.py             -> the converter, with a Python that has the requirements above
#   --dataset <file>                               -> the HDF5 file to read
#   --episode-id 42                                -> the episode to convert (all steps by default)
# Optional: --start-step 60 --end-step 70 (a window, end exclusive), --image-size 128 (resized frames; 0 = native
#   224), --no-images (JSON only), --output-dir <folder> (another output root)
export STABLEWM_HOME=$PWD/datasets/stablewm-data
python experiments/4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py \
    --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 --episode-id 42
```

Output: `outputs/<dataset-stem>/<YYYY-MM-DD_HH-MM-SS>_episode-<id>_steps-<s>-<e>/` next to the script, containing
the JSON file of the same name and `images/step_<t>.png` (linked from each state via `image` and `image_uri`).
`outputs/` is git-ignored. Other folders use the converter: the stage 8 record extraction of
[experiment 2](../../2.system-1-model-router-openjev/tests/8.test_episode_replay/README.md),
`prepare_episodes.py` of [experiment 5](../../5.router-confidence-network/README.md) and the round 1 dataset builder
there, which reads this default `outputs/` folder.

## JSON per state

| Section | Values | `state` vocabulary |
|---|---|---|
| `gripper` | `position_xyz`, `yaw`, `closure`, `closure_velocity`, `command`, `contact_raw`, `in_contact`, `held_block` | `state`: open / closing / holding / released / closed_empty / opening; `height_state`: at_table / low / high |
| `cube` | `position_xyz`, `yaw`, `quat_wxyz`, `block_id` | on_table / lifted |
| `cube_rel_gripper` | `delta_xyz`, `distance`, `distance_xy`, `dz`, `azimuth`, `elevation`, `yaw_rel`, `yaw_rel_sym` | in_gripper / above_cube / near / far; `yaw_state`: aligned / misaligned; `direction_xy`: +x / +x+y / +y / -x+y / -x / -x-y / -y / +x-y / centered; `direction_z`: above / level / below |
| `target` | `position_xyz`, `yaw` | |
| `target_rel_gripper` | same as above | above_target / near / far; `yaw_state` |
| `target_rel_cube` | same as above, `at_target` | at_target / near / far; `yaw_state` |
| `obstacles[]` | every other `privileged_block_k_*`, with `rel_gripper` | touching / near / far; `yaw_state` |
| `expert_action` | `values` = `action[t]` | `move`: move_xy / move_up / move_down / rotate / hold_position / none; `gripper`: close / open / neutral / none |

Context per state: `step`, `row`, `time`, `success`, `reward`, `image`, `image_uri`.

Top-level blocks: `conventions`, `state_vocabulary`, `blocks` (cube indices found) and `camera`, a pinhole
model of the stored frames (`front_pixels` camera: position, `xmat_world_from_cam`, fovy 45°, 224×224,
`focal_px`, `principal_point`) used by the web viewer in `3.web-viewer-3dperception/` to project 3D
points onto the images. `--camera-json` overrides it for datasets rendered with another camera.

Directions describe where the second object lies as seen from the first, in world axes: `azimuth`
is the angle of the horizontal offset from +x toward +y, `elevation` the angle above the horizontal
plane; `direction_xy` is the nearest of the 8 world directions (`centered` below 1 cm) and
`direction_z` is above / level / below (`level` below 1 cm).

Gripper state rules (closure = `proprio_gripper_opening`, 0 open, ~0.56 on a cube face, ~0.38 on a
cube diagonal): `open` whenever closure < 0.05 (finger jitter while open is ignored); else
`closing` / `opening` when |closure velocity| > 0.3; else `holding` when closure ≥ 0.35,
a block is within 2 cm and contact > 0.5; `released` when the same fingers are closed around the block
but the contact is gone (seen for several steps after placing the cube, before the fingers open);
`closed_empty` when closed with no block nearby; `open` otherwise.

## Tests

```bash
# Command Breakdown:
# cd experiments/4.test-scripts/2.episode-to-3dperception-convertion -> the converter folder (from the repository root)
# python -m unittest discover -s tests -v -> run every test file in tests/ (-s start folder, -v one line per test)
cd experiments/4.test-scripts/2.episode-to-3dperception-convertion
python -m unittest discover -s tests -v
```

- `tests/test_perception_math.py`: known-answer tests of every function on generated data
  (angle wrapping, quaternion yaw, relative poses, each state threshold, the gripper state
  machine, the action labels, multi-cube assembly).
- `tests/test_perception_dataset.py`: invariants on 18 episodes of the real file (skipped
  if the dataset is absent): quaternion order, tool pointing down, vectors reconstruct
  positions, `at_target` ≡ dataset `success`, holding ⇒ contact, lifted ⇒ holding,
  open → closing → holding ordering, full state-vocabulary coverage, action/motion sign.
