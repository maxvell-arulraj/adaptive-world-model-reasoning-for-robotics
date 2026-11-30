# 3D perception web viewer

A single-page viewer for the JSON produced by
[`2.episode-to-3dperception-convertion`](../2.episode-to-3dperception-convertion/): the raw dataset
frame on the left with the 3D metrics projected on top, every field of the selected state on the
right. No server, no build step, no external dependency: open `index.html` in a browser.

The raw frames are never modified; overlays are drawn on a transparent canvas above the image.

## Usage

1. Open [`index.html`](index.html) (double-click, or `xdg-open index.html`). Chromium/Chrome and
   Firefox are supported.
2. **Select run folder…** and pick a run folder of step 2, e.g.
   `2.episode-to-3dperception-convertion/outputs/cube_single_expert/<YYYY-MM-DD_HH-MM-SS>_episode-42_steps-0-201/`
   (it holds the JSON and `images/`). The browser only reads the files; nothing is uploaded.
3. Navigate with ◀ ▶, the slider, the step number, ▶ play, or the keyboard:
   `←` `→` previous / next state, `space` play / pause, `Home` / `End` first / last state.

## Layout

| Left | Right |
|---|---|
| Frame (zoomable) with the overlay | **Input**: run folder picker, run and camera info |
| **Legend and display**: per-item show/hide and colour, zoom, axis length, line width, labels, crisp pixels, axis colours, reset | **State**: navigation, play, and the discrete states of the step as chips |
| | **All fields of the selected state**: table scrollable in both directions, with a text filter and a toggle for the raw dataset inputs |

The chips show every discrete state of the step followed by the values it was derived from (3
decimals; the table keeps the full precision): `*.state` → distance, distance_xy, dz, direction_xy,
direction_z (relative sections) or closure, contact_raw (gripper) or z (cube); `*.yaw_state` →
`yaw_rel_sym` (the symmetric yaw offset the state is computed from; for a square cube `yaw_rel = 3.14`
still means aligned, `yaw_rel_sym = 0.000` says so directly); `height_state` → z; `at_target` →
distance; `success` → reward; `expert_action.move` / `.gripper` → the action values.

Colours and visibility are remembered per browser (localStorage); **reset** restores the defaults.

## What is drawn

The overlay is data-driven, so future datasets (several cubes, obstacles) need no change:

| JSON content | Drawn as |
|---|---|
| any section with `position_xyz` (gripper, cube, target, each obstacle) | circle + label |
| the same section when it also has `quat_wxyz` (cube) or `yaw` (gripper, target) | reference frame: x red, y green, z blue (the dot and the label use the item colour); the world frame at the origin is always listed |
| any `<a>_rel_<b>` section with `delta_xyz` (`cube_rel_gripper`, `target_rel_gripper`, `target_rel_cube`) | arrow from b's position to a's position, labelled with the distance in metres |
| `obstacles[k].rel_gripper.delta_xyz` | arrow from the gripper to the obstacle |
| `expert_action.values[0:3]` | arrow from the gripper, scaled by *action scale* (m per action unit); hidden by default |

Overlays ignore occlusion: a point hidden by the gripper is still drawn.

## Projection

The JSON's `camera` block (written by step 2) describes the dataset camera (`front_pixels`:
position, `xmat_world_from_cam`, fovy 45°, 224×224). A world point is projected with

```
p_cam = xmatᵀ · (p_world − position)        # camera looks along −z
u = cx + f · p_cam.x / (−p_cam.z)            # u to the right
v = cy − f · p_cam.y / (−p_cam.z)            # v downwards
f = (height / 2) / tan(fovy / 2) = 270.4 px
```

Validation: frames re-rendered from the dataset `qpos` with this camera are pixel-identical to the
stored frames (static steps), and the projected cube centre lands within ~1 px of the red cube over
hundreds of frames. The world origin is the robot base, at pixel (115, 76). Older JSON files without
a `camera` block fall back to the same camera built into `viewer-core.js` (a warning is shown).

## Files

| File | Role |
|---|---|
| `index.html` | page, styles and UI logic |
| `viewer-core.js` | DOM-free logic: camera / projection, rotations, overlay item discovery, table flattening, canvas drawing |
| `tests/test_core.html` | known-answer tests of `viewer-core.js` (open in a browser, or run the script below) |
| `tests/run_tests.sh` | runs the tests in headless Chromium and prints the result |
| `tests/visual_check.py` | screenshots the viewer on one state of a run folder with headless Chromium |

```bash
# Command Breakdown:
# cd experiments/4.test-scripts/3.web-viewer-3dperception -> the viewer folder (from the repository root)
# bash tests/run_tests.sh             -> run the known-answer tests of viewer-core.js in headless Chromium
# python tests/visual_check.py <run>  -> screenshot the viewer on one state of a converter run folder
#   --index 65                        -> the state to show (step index in the run)
#   --out /tmp/step65.png             -> where to write the screenshot
cd experiments/4.test-scripts/3.web-viewer-3dperception
bash tests/run_tests.sh
python tests/visual_check.py ../2.episode-to-3dperception-convertion/outputs/cube_single_expert/<run> --index 65 --out /tmp/step65.png
```
