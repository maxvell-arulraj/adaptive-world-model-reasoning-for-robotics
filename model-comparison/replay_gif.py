#!/usr/bin/env python3
"""Side-by-side animation of one short replay task: the adaptive reasoning system, the continuous policy, LeWM + CEM
and fast LeWM + CEM from the same start state, one panel each (the GIF at the top of the root README).

Nothing is planned again. Each panel restores the task's start state and replays the actions that controller executed
in the replay studies, rendering the front camera (224 x 224, the images the world models read) after every step:

* adaptive reasoning system: the actions of its source run (``runs/adaptive/<scene>/<scene>.json``) from the segment
  start, i.e. the task's 25 segment actions and then the rest of the run, up to the end of the run or of the budget;
* continuous policy: ``continuous_probe/replay_single/<task>.json`` (``continuous_replay_eval.py``);
* LeWM + CEM and fast LeWM + CEM: ``replay/runs/<lane>/<task>.json`` (``replay_eval.py``, CEM seed 42).

Every replayed path is compared with the positions logged by its source; the largest difference is printed, and a
difference above 1 mm stops the script. The goal check is the shared one of ``replay_lib.goal_check``.

The sources are git-ignored outputs of the replay studies. ``REPLAY_DIR`` and ``REPLAY_SOURCE_RUNS`` (read by
``replay_lib``) and ``--probe-dir`` point the script to another copy of them.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import replay_lib as rp

PANEL = 224
GAP = 12
HEADER = 38
CAPTION = 84
BG = (17, 24, 39)
WHITE = (243, 244, 246)
GRAY = (156, 163, 175)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
MAX_POSITION_ERROR_M = 1e-3

# Panel order and legend: name, two description lines (the second one of the adaptive panel is replaced by the
# router's choice of the step).
LANES = [
    ("adaptive", "Adaptive reasoning system", "router + confidence gate + LeWM", None),
    ("continuous", "Continuous policy", "MLP trained by behaviour cloning", "reads the robot state, no goal image"),
    ("lewm", "LeWM + CEM", "world model + CEM planner", "plans toward the goal image"),
    ("fast_lewm", "Fast LeWM + CEM", "faster world model + CEM planner", "plans toward the goal image"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


@contextmanager
def no_step_pixels(scene):
    """Skip the step-observation images (unused here); explicit ``render`` calls still work."""
    original = scene.env.get_pixel_observation
    scene.env.get_pixel_observation = lambda: np.empty((0,), dtype=np.uint8)
    try:
        yield
    finally:
        scene.env.get_pixel_observation = original


def lane_sources(task: dict, probe_dir: Path) -> dict:
    """Per lane: the executed actions, the positions logged after each of them, and (adaptive) the router's choices."""
    stem = rp.task_path(task["id"]).stem
    run = json.loads((rp.SOURCE_RUNS / task["scene"] / f"{task['scene']}.json").read_text())
    summary = json.loads((rp.SOURCE_RUNS / task["scene"] / "summary.json").read_text())
    s, n = task["start_step"], int(summary["steps"])
    idx = range(s, min(n, s + rp.BUDGET))
    states = run["states"]
    adaptive = {"actions": [states[i]["action"]["values"] for i in idx],
                "positions": [rp.logged_positions(states[i + 1], task["kind"]) for i in idx],
                "choices": [states[i]["action"].get("applied_choice") for i in idx],
                "branches": [states[i].get("branch") for i in idx],
                "stop_reason": summary["stop_reason"], "ends_run": n < s + rp.BUDGET}
    if not np.allclose(adaptive["actions"][:rp.SEGMENT], task["segment_actions"], atol=0, rtol=0):
        raise ValueError("source run actions differ from the task's segment actions")
    probe = json.loads((probe_dir / f"{stem}.json").read_text())
    out = {"adaptive": adaptive,
           "continuous": {"actions": [x["action"] for x in probe["steps"]], "positions": [x["positions"] for x in probe["steps"]]}}
    for lane in ("lewm", "fast_lewm"):
        rec = json.loads((rp.REPLAY_DIR / "runs" / lane / f"{stem}.json").read_text())
        out[lane] = {"actions": [x["action"] for x in rec["steps"]],
                     "positions": [{"gripper": x["gripper"], "closure": x["closure"], "cubes": x["cubes"]} for x in rec["steps"]]}
    return out


def replay(task: dict, src: dict) -> dict:
    """Restore the start state, replay the actions, render after every step and run the goal check."""
    scene = rp.light.make_scene(task["kind"], task["episodes"])
    with no_step_pixels(scene):
        for a in task["prefix_actions"]:
            scene.step([float(v) for v in a])
    start = rp.check_state(scene, task, "start")
    if not start["state_equal"]:
        raise ValueError(f"restored start state differs: {start}")
    frames, reach, worst = [scene.env.render(camera="front_pixels")], None, 0.0
    for k, (action, logged) in enumerate(zip(src["actions"], src["positions"]), start=1):
        with no_step_pixels(scene):
            scene.step([float(v) for v in action])
        pos = rp.positions(scene)
        worst = max(worst, rp.position_error(pos, logged))
        if reach is None and rp.goal_check(pos, task["goal"])["reached"]:
            reach = k
        frames.append(scene.env.render(camera="front_pixels"))
    if worst > MAX_POSITION_ERROR_M:
        raise ValueError(f"replayed path drifts from the logged one by {worst:.2e} m")
    return {"frames": frames, "reach": reach, "max_position_error": worst}


def status(k: int, res: dict) -> tuple[str, tuple]:
    if res["reach"] is not None and k >= res["reach"]:
        return f"goal reached at step {res['reach']}", GREEN
    if k >= rp.BUDGET:
        return f"goal not reached in {rp.BUDGET} steps", RED
    return "goal not reached yet", GRAY


def adaptive_line(k: int, src: dict) -> str:
    """The adaptive panel's live line: who acted at this step (the router's choice, or the world-model branch)."""
    last = len(src["actions"])
    if src["ends_run"] and k >= last:
        return f"run {src['stop_reason']} at step {last}"
    if k == 0:
        return "router: -"
    if src["branches"][k - 1] == "world_model":
        return "gate rejected: LeWM plans"
    return f"router: {src['choices'][k - 1]}"


def gif_palette(frames: list, colors: int) -> Image.Image:
    """Shared palette: the frames' main colours (every fifth frame) plus the exact legend colours."""
    fixed = [BG, WHITE, GRAY, GREEN, RED]
    sample = Image.new("RGB", (frames[0].width, frames[0].height * len(frames[::5])))
    for i, f in enumerate(frames[::5]):
        sample.paste(f, (0, i * f.height))
    q = sample.quantize(colors=colors - len(fixed), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    entries = q.getpalette()[:3 * (colors - len(fixed))] + [v for c in fixed for v in c]
    pal = Image.new("P", (1, 1))
    pal.putpalette(entries + [0] * (768 - len(entries)))
    return pal


def compose(task: dict, results: dict, sources: dict, k: int) -> Image.Image:
    width = GAP + len(LANES) * (PANEL + GAP)
    img = Image.new("RGB", (width, HEADER + PANEL + CAPTION), BG)
    d = ImageDraw.Draw(img)
    d.text((GAP, 11), "Same start state, goal = the state 25 steps later, 50-step budget", font=font(14, True), fill=WHITE)
    d.text((width - GAP, 11), f"step {k:>2} / {rp.BUDGET}", font=font(14, True), fill=WHITE, anchor="ra")
    for p, (lane, name, line2, line3) in enumerate(LANES):
        res, src = results[lane], sources[lane]
        x = GAP + p * (PANEL + GAP)
        img.paste(Image.fromarray(res["frames"][min(k, len(res["frames"]) - 1)]), (x, HEADER))
        y = HEADER + PANEL + 6
        d.text((x, y), name, font=font(14, True), fill=WHITE)
        d.text((x, y + 20), line2, font=font(11), fill=GRAY)
        d.text((x, y + 36), adaptive_line(k, src) if lane == "adaptive" else line3, font=font(11), fill=GRAY)
        text, colour = status(k, res)
        d.text((x, y + 55), text, font=font(12, True), fill=colour)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="s1286@025", help="one-cube replay task id (scene@segment start)")
    p.add_argument("--probe-dir", type=Path, default=rp.light.HERE / "continuous_probe" / "replay_single")
    p.add_argument("--out", type=Path, default=rp.light.HERE / "figures" / "replay_comparison.gif")
    p.add_argument("--first-ms", type=int, default=500, help="display time of the start frame")
    p.add_argument("--step-ms", type=int, default=180, help="display time of each following frame")
    p.add_argument("--last-ms", type=int, default=700, help="display time of the last frame")
    p.add_argument("--colors", type=int, default=256, help="size of the shared GIF palette (at most 256)")
    args = p.parse_args()

    meta = next(t for t in rp.load_index()["tasks"] if t["id"] == args.task)
    if meta["kind"] != "single" or meta["excluded"]:
        raise ValueError(f"{args.task}: a one-cube task that is not excluded is needed")
    task = rp.load_task(meta)
    sources = lane_sources(task, args.probe_dir)
    results = {}
    for lane, *_ in LANES:
        results[lane] = replay(task, sources[lane])
        print(f"{lane:<10} steps {len(results[lane]['frames']) - 1:>2}, first reach {results[lane]['reach']}, "
              f"largest difference to the logged path {results[lane]['max_position_error']:.1e} m")

    frames = [compose(task, results, sources, k) for k in range(rp.BUDGET + 1)]
    palette = gif_palette(frames, args.colors)
    indexed =[f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [args.first_ms] + [args.step_ms] * (len(frames) - 2) + [args.last_ms]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(args.out, save_all=True, append_images=indexed[1:], duration=durations, loop=0, optimize=False, disposal=1)
    print(f"{args.out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
