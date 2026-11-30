#!/usr/bin/env python3
"""Tables of the comparison: success, step and episode times, router / computed-path shares, error labels.

Reads ``runs/<model>/<scene id>/<scene id>.json`` (the full rollout of ``adaptive_wm.loop.run_episode``) for every
model and scene of ``scenes_v1.json`` and ``goals/expert_reference.json`` (the expert row), and writes
``results/summary.md``, ``results/errors.md`` and ``results/runs.csv``.

Time measures (seconds, wall clock of the loop):

* **step time** = ``timing.step_seconds`` of a step driven by the model (decision + simulator step; injected
  disturbance steps and the settling steps are left out);
* **decision time** = the model part of it (router questions + gate network + world-model planning + policy call);
* **episode time** = ``wall_seconds`` of the run: scene set-up to the end of the settling check.

**Error labels** (one per failed run; two-cube runs say which cube was handled when the run stopped):

* ``no_grasp_attempt``: the fingers never closed on the handled cube (approach failure);
* ``closed_far_from_cube``: the fingers closed, but never with the gripper within 5 cm of the cube (the gripper never
  reached the cube: approach failure, not a missed grasp);
* ``grasp_missed``: the fingers closed at least once near the cube, the cube was never lifted (``+pushed``: the cube
  was moved more than 3 cm on the table);
* ``holding_not_placed``: the cube was lifted and is still held at the stop (carry or placement not finished);
* ``lost_after_lift``: the cube was lifted, then released or dropped away from its target;
* ``unstable_after_place``: the rules saw the task finished, the settling check failed;
* ``router_finished_early``: the router answered ``finished`` while the task was not done;
* ``cube 1 knocked off target`` (two cubes): cube 1 was placed on its target, then moved off it while cube 2 was
  handled (the timeline names the driver of the 5 steps before), so the run went back to cube 1 and did not finish.

The stop reason (``step_cap``, ``stalled``, ...) is kept next to the label.

**Plan effects** (mechanism behind the labels): every world-model plan (5 executed steps) is classed by the situation
it starts in (fingers open / grasping / after a failed grasp / cube lifted) and measured on the stored states:
change of the gripper-cube distance, lift, drop of a lifted cube, change of the cube-target distance. Windows of 5
router steps of the router-alone runs give the reference.

**Disturbances that fired**: a disturbance of a ``single_disturbed`` scene starts only when its trigger state comes
up, so the table counts per model and disturbance type the runs where it fired; a model that never reaches the
trigger state runs that scene undisturbed.

    <test 9 venv>/bin/python analyse.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "results"
MODELS = ["router", "adaptive", "continuous", "lewm", "fast_lewm"]
NAMES = {"expert": "Expert (OGBench oracle, reference)", "router": "Router alone (System 1)", "adaptive": "Router + computed path (gate + LeWM / CEM)",
         "continuous": "Continuous policy (MLP)", "lewm": "LeWM + CEM", "fast_lewm": "Fast LeWM + CEM"}
SETS = ["single_clean", "single_disturbed", "two_cube"]
LIFT_Z = 0.04            # cube centre above 4 cm: lifted (2 cm on the table)


def set_of(scene: dict) -> str:
    return "two_cube" if scene["kind"] == "two" else ("single_disturbed" if scene["plan"] else "single_clean")


def pct(x: list, q: float) -> float | None:
    return float(np.percentile(x, q)) if len(x) else None


def fmt(v, nd=1, scale=1.0) -> str:
    return "-" if v is None else f"{v * scale:.{nd}f}"


def cube_events(states: list[dict]) -> dict:
    """Per handled cube: grasp attempts, lift and drop steps, start position (for the 'pushed' check)."""
    ev: dict = {}
    prev_f = None
    for s in states:
        k = int(s.get("handled_cube") or 1)
        e = ev.setdefault(k, {"attempts": [], "attempt_cm": [], "lifts": [], "drops": [], "start": s["cube"]["position_xyz"], "lifted_now": False,
                              "max_push": 0.0})
        f = s["router"]["fingers"]
        if f == "closing" and prev_f not in ("closing", "holding"):
            e["attempts"].append(s["step"])
            e["attempt_cm"].append(100 * float(s["cube_rel_gripper"]["distance"]))     # gripper-cube distance when the fingers start closing
        prev_f = f
        z = s["cube"]["position_xyz"][2]
        lifted = z > LIFT_Z
        if lifted and not e["lifted_now"]:
            e["lifts"].append(s["step"])
        if e["lifted_now"] and not lifted and not s.get("target_rel_cube", {}).get("at_target", False):
            e["drops"].append(s["step"])
        e["lifted_now"] = lifted
        if not e["lifts"]:
            d = np.linalg.norm(np.asarray(s["cube"]["position_xyz"][:2]) - np.asarray(e["start"][:2]))
            e["max_push"] = max(e["max_push"], float(d))
    return ev


def label_run(d: dict) -> tuple[str, str]:
    """(label, timeline text) of one run."""
    s = d["summary"]
    states = [x for x in d["states"] if not x.get("settle")]
    ev = cube_events(states)
    last = states[-1]
    k = int(last.get("handled_cube") or 1)
    e = ev.get(k, {"attempts": [], "lifts": [], "drops": [], "lifted_now": False, "max_push": 0.0})
    parts = []
    for kk, ee in sorted(ev.items()):
        pre = f"cube {kk}: " if d["scene"] == "two" else ""
        parts.append(pre + f"{len(ee['attempts'])} grasp attempts" +
                     (f" (first at {ee['attempts'][0]}, {ee['attempt_cm'][0]:.1f} cm from the cube; median {np.median(ee['attempt_cm']):.1f} cm)" if ee["attempts"] else "") +
                     (f", lifted at {ee['lifts'][0]}" if ee["lifts"] else ", never lifted") + (f", {len(ee['drops'])} drops" if ee["drops"] else ""))
    knocked = None                                   # two cubes: cube 1 placed on its target, later moved off it
    if d["scene"] == "two":
        placed_at = None
        for n, x in enumerate(states):
            p = x.get("placement") or {}
            if p.get("placed_1") and placed_at is None:
                placed_at = x["step"]
            elif placed_at is not None and p.get("placed_1") is False and knocked is None:
                drivers = Counter(y.get("branch") for y in states[max(0, n - 5): n])
                knocked = (placed_at, x["step"], drivers.most_common(1)[0][0], p.get("cube1_to_target_cm"))
        if knocked:
            parts.append(f"cube 1 placed at {knocked[0]}, moved off its target at {knocked[1]} ({knocked[3]} cm; driver of the 5 steps before: "
                         f"{knocked[2]})")
    inj = s.get("injections_actual") or []
    if inj:
        parts.append("disturbance " + ", ".join(f"{i['name']} at {i['step']}" for i in inj))
    wm = s.get("world_model") or {}
    if wm:
        parts.append(f"{wm['plans']} world-model plans ({wm['executed_steps']} steps), first at {(s.get('gate') or {}).get('first_hand_over_step')}")
    parts.append(f"stop {s['stop_reason']} at {s['steps']}")
    timeline = "; ".join(parts)
    if s["stable_success"]:
        return "success", timeline
    stop = s["stop_reason"]
    if stop == "finished":
        lab = "unstable_after_place"
    elif stop == "router_finished":
        lab = "router_finished_early"
    elif knocked and k == 1:
        return "cube 1 knocked off target", timeline
    elif not e["attempts"]:
        lab = "no_grasp_attempt"
    elif not e["lifts"] and min(e["attempt_cm"]) > 5.0:
        lab = "closed_far_from_cube"
    elif not e["lifts"]:
        lab = "grasp_missed" + ("+pushed" if e["max_push"] > 0.03 else "")
    elif e["lifted_now"]:
        lab = "holding_not_placed"
    else:
        lab = "lost_after_lift"
    if d["scene"] == "two" and stop not in ("finished", "router_finished"):
        lab = f"cube {k}: {lab}"
    return lab, timeline


SITUATIONS = ["approach (fingers open)", "grasping (cube on the table)", "after a failed grasp", "cube lifted"]


def situation(s: dict) -> str:
    """Situation of a stored state, for the plan-effect table."""
    if s["cube"]["position_xyz"][2] > LIFT_Z:
        return "cube lifted"
    f = s["router"]["fingers"]
    if f in ("closed_empty", "opening"):
        return "after a failed grasp"
    if f in ("closing", "holding"):
        return "grasping (cube on the table)"
    return "approach (fingers open)"


def window_effect(states: list[dict], i: int, j: int) -> dict | None:
    """Effect of the steps ``states[i:j]`` (their actions), read on ``states[i]`` and ``states[j]`` (or the last state).

    Gripper-cube and cube-target distance changes in cm; ``lifted`` / ``dropped``: the cube left the table / fell back
    away from its target inside the window. None when the handled cube changes inside the window (two-cube runs)."""
    j = min(j, len(states) - 1)
    if j <= i or states[i].get("handled_cube") != states[j].get("handled_cube"):
        return None
    a, b = states[i], states[j]
    up0 = a["cube"]["position_xyz"][2] > LIFT_Z
    ups = [x["cube"]["position_xyz"][2] > LIFT_Z for x in states[i + 1: j + 1]]
    at_t = [x.get("target_rel_cube", {}).get("at_target", False) for x in states[i + 1: j + 1]]
    return {"situation": situation(a),
            "gripper_cube_cm": 100 * (b["cube_rel_gripper"]["distance"] - a["cube_rel_gripper"]["distance"]),
            "cube_target_cm": 100 * (b["target_rel_cube"]["distance"] - a["target_rel_cube"]["distance"]),
            "lifted": (not up0) and any(ups),
            "dropped": up0 and any((not u) and (not t) for u, t in zip(ups, at_t))}


def plan_effects(d: dict, model: str) -> list[dict]:
    """One effect record per world-model plan (router + computed path: a computed-path plan; LeWM alone and fast LeWM
    alone: one plan of the actor), and for the router alone one record per window of 5 router steps (reference)."""
    states = [x for x in d["states"] if not x.get("settle") and "action" in x]
    out = []
    if model == "router":
        i = 0
        while i + 5 <= len(states):
            if all(x.get("branch") == "system1" for x in states[i: i + 5]):
                e = window_effect(states, i, i + 5)
                if e:
                    out.append(e)
                i += 5
            else:
                i += 1
        return out
    starts = []
    for n, x in enumerate(states):
        if model == "adaptive" and x.get("branch") == "world_model" and not x["world_model"]["committed"]:
            starts.append(n)
        elif model in ("lewm", "fast_lewm") and x.get("branch") == "policy" and (x.get("policy") or {}).get("planned"):
            starts.append(n)
    start_set = set(starts)
    same = "world_model" if model == "adaptive" else "policy"
    for i in starts:
        j = i + 1
        while j < len(states) and states[j].get("branch") == same and j not in start_set:
            j += 1
        e = window_effect(states, i, j)
        if e:
            out.append(e)
    return out


def far_gripper(d: dict) -> dict:
    """Gripper command (5th action value, > 0 = close) of the steps with the gripper more than 5 cm from the handled
    cube, per branch (system1 / world_model / policy)."""
    out = defaultdict(list)
    for x in d["states"]:
        if x.get("settle") or "action" not in x or x.get("branch") not in ("system1", "world_model", "policy"):
            continue
        if x["cube_rel_gripper"]["distance"] > 0.05:
            a = x["action"]["values"] if isinstance(x["action"], dict) else x["action"]
            out[x["branch"]].append(float(a[4]))
    return dict(out)


def gate_profile(d: dict) -> dict:
    """Gate scores of the router steps in the approach situation (fingers open, cube on the table), before and after
    the first failed grasp of the run (fingers closed on nothing), with the threshold of the run."""
    states = [x for x in d["states"] if not x.get("settle") and "action" in x]
    out = {"before": [], "after": [], "threshold": None}
    failed = False
    for x in states:
        if x["router"]["fingers"] == "closed_empty":
            failed = True
        g = x.get("gate") or {}
        if x.get("branch") == "system1" and g.get("score") is not None and situation(x) == "approach (fingers open)":
            out["after" if failed else "before"].append(float(g["score"]))
            out["threshold"] = g.get("threshold")
    return out


def run_metrics(d: dict) -> dict:
    s = d["summary"]
    states = [x for x in d["states"] if not x.get("settle") and "action" in x]
    steps = {"all": [], "system1": [], "world_model": [], "world_model_plan": [], "world_model_committed": [], "policy": []}
    dec = []
    for x in states:
        b = x.get("branch")
        if b not in ("system1", "world_model", "policy"):
            continue
        tm = x["timing"]
        st = tm["step_seconds"]
        steps["all"].append(st)
        steps[b].append(st)
        if b == "world_model":
            steps["world_model_committed" if x["world_model"]["committed"] else "world_model_plan"].append(st)
        dec.append(tm.get("next_action_seconds", 0) + tm.get("movement_seconds", 0) + tm.get("network_seconds", 0) + tm.get("plan_seconds", 0)
                   + tm.get("policy_seconds", 0))
    br = s["branches"]
    g = s.get("gate") or {}
    return {"stable_success": bool(s["stable_success"]), "stop": s["stop_reason"], "steps": int(s["steps"]), "wall_seconds": float(s["wall_seconds"]),
            "step_seconds": steps, "decision_seconds": dec, "system1_steps": br.get("system1", 0), "world_model_steps": br.get("world_model", 0),
            "policy_steps": br.get("policy", 0), "injection_steps": br.get("injection", 0), "router_asked": br.get("router_asked", 0),
            "plans": (s.get("world_model") or {}).get("plans", 0) or (s.get("policy") or {}).get("plans", 0) or 0,
            "gate_would_reject": g.get("would_reject_in_shadow", 0), "gate_rejected": g.get("rejected_applied", 0),
            "gate_overridden": g.get("rejections_overridden", 0), "grasp_attempts": s.get("grasp_attempts"),
            "disturbance_happened": bool(s.get("injections_actual"))}


def collect() -> tuple[list, dict, list, dict]:
    """(scenes, expert rows by scene id, per-run CSV rows, per[model][scene id] = run metrics)."""
    scenes = json.loads((HERE / "scenes_v1.json").read_text())["scenes"]
    expert = {r["id"]: r for r in json.loads((HERE / "goals" / "expert_reference.json").read_text())["scenes"]}
    rows, per = [], defaultdict(dict)
    for sc in scenes:
        for m in MODELS:
            f = RUNS / m / sc["id"] / f"{sc['id']}.json"
            if not f.exists():
                if (RUNS / m / sc["id"] / "error.txt").exists():
                    per[m][sc["id"]] = {"error": True}
                continue
            d = json.loads(f.read_text())
            met = run_metrics(d)
            met["label"], met["timeline"] = label_run(d)
            met["effects"] = plan_effects(d, m)
            met["gate_profile"] = gate_profile(d) if m in ("router", "adaptive") else None
            met["far_gripper"] = far_gripper(d)
            met["attempt_cm"] = [x for e in cube_events([s for s in d["states"] if not s.get("settle")]).values() for x in e["attempt_cm"]]
            per[m][sc["id"]] = met
            rows.append({"model": m, "scene": sc["id"], "set": set_of(sc), "stable_success": met["stable_success"], "stop": met["stop"],
                         "steps": met["steps"], "wall_seconds": round(met["wall_seconds"], 2),
                         "step_ms_mean": round(1000 * float(np.mean(met["step_seconds"]["all"])), 1) if met["step_seconds"]["all"] else "",
                         "system1_steps": met["system1_steps"], "world_model_steps": met["world_model_steps"], "policy_steps": met["policy_steps"],
                         "injection_steps": met["injection_steps"], "plans": met["plans"], "grasp_attempts": met["grasp_attempts"],
                         "gate_would_reject": met["gate_would_reject"], "gate_rejected": met["gate_rejected"], "label": met["label"],
                         "timeline": met["timeline"]})
    # Scenes already solved at the start (the cube of the dataset episode starts on its target): every model stops at
    # step 0 with "finished". They test nothing, so they are left out of every table and figure (listed in TRIVIAL).
    TRIVIAL.clear()
    for sc in scenes:
        runs = [per[m][sc["id"]] for m in MODELS if sc["id"] in per[m] and "error" not in per[m][sc["id"]]]
        if runs and all(v["steps"] == 0 for v in runs):
            TRIVIAL.append(sc["id"])
    for r in rows:
        r["trivial"] = r["scene"] in TRIVIAL
    scenes = [sc for sc in scenes if sc["id"] not in TRIVIAL]
    expert = {k: v for k, v in expert.items() if k not in TRIVIAL}
    for m in list(per):
        per[m] = {k: v for k, v in per[m].items() if k not in TRIVIAL}
    return scenes, expert, rows, per


TRIVIAL: list[str] = []


def main() -> None:
    scenes, expert, rows, per = collect()
    OUT.mkdir(exist_ok=True)
    if rows:
        with (OUT / "runs.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    sid_set = {sc["id"]: set_of(sc) for sc in scenes}
    n_used = sum(1 for r in rows if not r["trivial"])
    L = [f"# Model comparison: results ({n_used} runs on {len(scenes)} scenes)", ""]
    if TRIVIAL:
        L += [f"Left out: {len(TRIVIAL)} scenes start with the cube already on its target ({', '.join(TRIVIAL)}); every model stops at step 0 "
              f"with \"finished\" ({len(rows) - n_used} runs, still in `runs.csv` with `trivial` = True).", ""]
    L += ["## Stable success per scene set", "", "| Model | " + " | ".join(SETS) + " | All |", "|---|" + "---|" * (len(SETS) + 1)]
    ex = [expert[sc["id"]] for sc in scenes if sc["id"] in expert]
    cells = [f"{sum(r['stable_success'] for r in ex if sid_set[r['id']] == st)}/{sum(1 for r in ex if sid_set[r['id']] == st)}" for st in SETS]
    L.append(f"| {NAMES['expert']} | " + " | ".join(cells) + f" | {sum(r['stable_success'] for r in ex)}/{len(ex)} |")
    for m in MODELS:
        runs = {k: v for k, v in per[m].items() if "error" not in v}
        if not runs and not per[m]:
            continue
        cells = [f"{sum(v['stable_success'] for k, v in runs.items() if sid_set[k] == st)}/{sum(1 for k in runs if sid_set[k] == st)}" for st in SETS]
        errs = sum(1 for v in per[m].values() if "error" in v)
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + f" | {sum(v['stable_success'] for v in runs.values())}/{len(runs)}" +
                 (f" ({errs} crashed)" if errs else "") + " |")
    L += ["", "(Expert: clean scenes only; the disturbances are not applied to it.)", ""]

    # A disturbance fires only when its trigger state comes up (early_close: lowering onto the cube with the fingers
    # 2 to 4.5 cm above its centre; offcentre_close and repeated_close: the "close the gripper" stage with the fingers
    # still open). A model that never passes through that state runs the scene undisturbed.
    kinds = sorted({k.split("-", 1)[1] for k, st in sid_set.items() if st == "single_disturbed"})
    L += ["Disturbances that fired (runs with the disturbance / scenes; stable among the disturbed runs in brackets):", "",
          "| Model | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for m in MODELS:
        runs = {k: v for k, v in per[m].items() if "error" not in v and sid_set.get(k) == "single_disturbed"}
        if not runs:
            continue
        cells = []
        for kd in kinds:
            sel = [v for k, v in runs.items() if k.endswith("-" + kd)]
            hit = [v for v in sel if v.get("disturbance_happened")]
            cells.append(f"{len(hit)}/{len(sel)} ({sum(v['stable_success'] for v in hit)} stable)")
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Time per step and per episode", "",
          "Step time = decision + simulator step of the model-driven steps; decision = the model part only; episode = set-up to the end of the settling check.", "",
          "| Model | Steps timed | Step mean (ms) | Step p50 | Step p95 | Decision mean (ms) | Decision p50 | Decision p95 | Episode mean (s) | Episode p50 | Episode p95 | Episode mean, successes only (s) | Steps per success (mean) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        runs = [v for v in per[m].values() if "error" not in v]
        if not runs:
            continue
        st = [x for v in runs for x in v["step_seconds"]["all"]]
        de = [x for v in runs for x in v["decision_seconds"]]
        ep = [v["wall_seconds"] for v in runs]
        eps = [v["wall_seconds"] for v in runs if v["stable_success"]]
        sps = [v["steps"] for v in runs if v["stable_success"]]
        L.append(f"| {NAMES[m]} | {len(st)} | {fmt(np.mean(st), 1, 1000)} | {fmt(pct(st, 50), 1, 1000)} | {fmt(pct(st, 95), 1, 1000)} | "
                 f"{fmt(np.mean(de), 1, 1000)} | {fmt(pct(de, 50), 1, 1000)} | {fmt(pct(de, 95), 1, 1000)} | {fmt(np.mean(ep))} | {fmt(pct(ep, 50))} | "
                 f"{fmt(pct(ep, 95))} | {fmt(np.mean(eps) if eps else None)} | {fmt(np.mean(sps) if sps else None)} |")
    exs = [r["steps"] for r in ex if r["stable_success"]]
    L += ["", f"Reference: the expert (scripted oracle, not a learned model) needs {np.mean(exs):.1f} steps per success on the same scenes "
              f"(one cube {np.mean([r['steps'] for r in ex if r['kind'] == 'single']):.1f}, two cubes {np.mean([r['steps'] for r in ex if r['kind'] == 'two']):.1f})."]
    for st_name in SETS:
        L += ["", f"Per set: {st_name}", "", "| Model | Runs | Step mean (ms) | Step p50 | Step p95 | Episode mean (s) | Episode p50 | Episode p95 |", "|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            runs = [v for k, v in per[m].items() if "error" not in v and sid_set[k] == st_name]
            if not runs:
                continue
            st = [x for v in runs for x in v["step_seconds"]["all"]]
            ep = [v["wall_seconds"] for v in runs]
            L.append(f"| {NAMES[m]} | {len(runs)} | {fmt(np.mean(st), 1, 1000)} | {fmt(pct(st, 50), 1, 1000)} | {fmt(pct(st, 95), 1, 1000)} | "
                     f"{fmt(np.mean(ep))} | {fmt(pct(ep, 50))} | {fmt(pct(ep, 95))} |")

    ad = [v for v in per["adaptive"].values() if "error" not in v]
    if ad:
        s1 = sum(v["system1_steps"] for v in ad)
        wm = sum(v["world_model_steps"] for v in ad)
        plans = sum(v["plans"] for v in ad)
        acc = sum(v["system1_steps"] for v in ad)
        L += ["", "## Router + computed path: who decided", "",
              f"Executed model steps: router (System 1) {s1} ({100 * s1 / max(1, s1 + wm):.1f} %), computed path (LeWM / CEM) {wm} "
              f"({100 * wm / max(1, s1 + wm):.1f} %); injected disturbance steps not counted.",
              f"Decisions: {acc} router proposals executed, {plans} world-model plans (one plan = {5} executed steps) -> computed path "
              f"{100 * plans / max(1, acc + plans):.1f} % of the decisions. Runs with at least one hand-over: {sum(1 for v in ad if v['plans'])} of {len(ad)}.",
              f"Gate rejections applied {sum(v['gate_rejected'] for v in ad)}, overridden by the bounded hand-over {sum(v['gate_overridden'] for v in ad)}.", "",
              "| Steps of | Count | Mean (ms) | p50 | p95 |", "|---|---|---|---|---|"]
        for key, name in (("system1", "router (System 1)"), ("world_model", "computed path, all steps"), ("world_model_plan", "computed path, planning steps"),
                          ("world_model_committed", "computed path, committed steps of a plan")):
            x = [t for v in ad for t in v["step_seconds"][key]]
            L.append(f"| {name} | {len(x)} | {fmt(np.mean(x) if x else None, 1, 1000)} | {fmt(pct(x, 50), 1, 1000)} | {fmt(pct(x, 95), 1, 1000)} |")
        L += ["", "Per set:", "", "| Set | Runs | Router steps | Computed-path steps | Computed-path share | Runs with hand-over |", "|---|---|---|---|---|---|"]
        for st_name in SETS:
            r = [v for k, v in per["adaptive"].items() if "error" not in v and sid_set[k] == st_name]
            a1, a2 = sum(v["system1_steps"] for v in r), sum(v["world_model_steps"] for v in r)
            L.append(f"| {st_name} | {len(r)} | {a1} | {a2} | {100 * a2 / max(1, a1 + a2):.1f} % | {sum(1 for v in r if v['plans'])} |")
        ro = per["router"]
        pairs = [(k, ro[k], v) for k, v in per["adaptive"].items() if k in ro and "error" not in v and "error" not in ro[k]]
        if pairs:
            c = Counter()
            extra = []
            for k, a, b in pairs:
                if not b["plans"]:
                    c["no hand-over"] += 1
                elif b["stable_success"] and not a["stable_success"]:
                    c["rescued"] += 1
                elif a["stable_success"] and not b["stable_success"]:
                    c["lost"] += 1
                elif a["stable_success"] and b["stable_success"]:
                    c["faster" if b["steps"] < a["steps"] else "slower" if b["steps"] > a["steps"] else "same steps"] += 1
                    extra.append(b["steps"] - a["steps"])
                else:
                    c["both failed"] += 1
            sw = sum(v["gate_would_reject"] for _, v, _ in pairs)
            L += ["", f"Paired with router alone ({len(pairs)} scenes): " + ", ".join(f"{k} {n}" for k, n in sorted(c.items())) +
                  (f"; extra steps when both stable with a hand-over: mean {np.mean(extra):+.1f}" if extra else "") +
                  f". In the router-alone runs the gate would have rejected {sw} proposals (shadow mode, all scopes counted by the loop's rule)."]

    L += ["", "## Grasp attempts (fingers start to close)", "",
          "Distance between the gripper and the handled cube when the fingers start closing (a good grasp closes within about 2 cm).", "",
          "| Model | Runs | Attempts | Attempts per run (mean) | Distance p50 (cm) | Distance p95 (cm) | Within 2 cm |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        runs = [v for v in per[m].values() if "error" not in v]
        x = [a for v in runs for a in v["attempt_cm"]]
        if runs and x:
            L.append(f"| {NAMES[m]} | {len(runs)} | {len(x)} | {len(x) / len(runs):.1f} | {pct(x, 50):.1f} | {pct(x, 95):.1f} | "
                     f"{100 * np.mean([a <= 2 for a in x]):.0f} % |")

    L += ["", "## Gripper command far from the cube", "",
          "Steps with the gripper more than 5 cm from the handled cube; the 5th action value closes the fingers when above 0.", "",
          "| Model | Steps of | Steps | Close command (> 0) | Mean gripper value |", "|---|---|---|---|---|"]
    for m in MODELS:
        by = defaultdict(list)
        for v in per[m].values():
            if "error" not in v:
                for b, x in v["far_gripper"].items():
                    by[b] += x
        for b, name in (("system1", "router"), ("world_model", "computed path"), ("policy", "the model")):
            x = by.get(b)
            if x:
                L.append(f"| {NAMES[m]} | {name} | {len(x)} | {100 * np.mean([g > 0 for g in x]):.1f} % | {np.mean(x):+.2f} |")

    L += ["", "## Gate score on router approach steps, before and after the first failed grasp", "",
          "Router steps with the fingers open and the cube on the table; score above the threshold = the gate calls the proposal risky "
          "(router alone: shadow mode, nothing changed).", "",
          "| Model | Part of the run | Steps | Score mean | Score p50 | Above threshold |", "|---|---|---|---|---|---|"]
    for m in ("router", "adaptive"):
        gp = [v["gate_profile"] for v in per[m].values() if "error" not in v and v.get("gate_profile")]
        if not gp:
            continue
        thr = next((g["threshold"] for g in gp if g["threshold"] is not None), None)
        for part, name in (("before", "before the first failed grasp"), ("after", "after the first failed grasp")):
            x = [s for g in gp for s in g[part]]
            if x:
                L.append(f"| {NAMES[m]} | {name} | {len(x)} | {np.mean(x):.2f} | {pct(x, 50):.2f} | "
                         f"{100 * np.mean([s >= thr for s in x]):.0f} % |" if thr is not None else f"| {NAMES[m]} | {name} | {len(x)} | {np.mean(x):.2f} | {pct(x, 50):.2f} | - |")

    L += ["", "## What one world-model plan does (5 executed steps), by the situation it starts in", "",
          "Router alone: windows of 5 router steps of the router-alone runs, as a reference. Distance changes in cm "
          "(negative = closer); lifted = the cube left the table during the plan; dropped = a lifted cube fell back away from its target.", "",
          "| Model | Start situation | Plans | Gripper-cube change, mean (cm) | Closer by 1 cm or more | Farther by 1 cm or more | Lifted | Dropped | Cube-target change, mean (cm) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in ("router", "adaptive", "lewm", "fast_lewm"):
        eff = [e for v in per[m].values() if "error" not in v for e in v["effects"]]
        for sit in SITUATIONS:
            r = [e for e in eff if e["situation"] == sit]
            if not r:
                continue
            g = [e["gripper_cube_cm"] for e in r]
            L.append(f"| {NAMES[m]} | {sit} | {len(r)} | {np.mean(g):+.2f} | {100 * np.mean([x <= -1 for x in g]):.0f} % | "
                     f"{100 * np.mean([x >= 1 for x in g]):.0f} % | {sum(e['lifted'] for e in r)} | {sum(e['dropped'] for e in r)} | "
                     f"{np.mean([e['cube_target_cm'] for e in r]):+.2f} |")

    L += ["", "## Error labels (failed runs)", "", "| Model | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    E = ["# Error analysis", "", "Labels: see `analyse.py`. One line per failed run (scene, label, timeline).", ""]
    for m in MODELS:
        runs = {k: v for k, v in per[m].items() if "error" not in v}
        if not runs:
            continue
        cells = []
        for st_name in SETS:
            cnt = Counter(v["label"] for k, v in runs.items() if sid_set[k] == st_name and not v["stable_success"])
            cells.append(", ".join(f"{lab} {n}" for lab, n in cnt.most_common()) or "-")
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
        fails = [(k, v) for k, v in runs.items() if not v["stable_success"]]
        E += [f"## {NAMES[m]}: {len(fails)} failed of {len(runs)}", ""]
        tot = Counter(v["label"] for _, v in fails)
        E += ["Labels: " + (", ".join(f"{lab} {n}" for lab, n in tot.most_common()) or "none"), ""]
        stops = Counter(v["stop"] for _, v in fails)
        E += ["Stop reasons: " + (", ".join(f"{s} {n}" for s, n in stops.most_common()) or "none"), ""]
        if fails:
            E += ["| Scene | Set | Label | Timeline |", "|---|---|---|---|"]
            E += [f"| {k} | {sid_set[k]} | {v['label']} | {v['timeline']} |" for k, v in fails]
        E.append("")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "errors.md").write_text("\n".join(E) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
