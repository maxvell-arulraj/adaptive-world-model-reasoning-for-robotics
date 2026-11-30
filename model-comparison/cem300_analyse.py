#!/usr/bin/env python3
"""CEM 300 rerun of the adaptive reasoning system: tables of ``cem300/results/`` (``summary.md``, ``summary.json``, ``runs.csv``).

Why: the adaptive reasoning system's computed path uses a CEM search of 900 samples / top 90 (design v3), the world models of
the comparison the upstream LeWM search of 300 / top 30. ``cem300_run_all.sh`` runs the adaptive reasoning system again with
300 / top 30 so that every world-model planner uses the same search size.

What was run (``cem300/runs/adaptive``): only the 20 scenes where the adaptive reasoning system handed over to the computed
path in the full-task comparison. Before the first hand-over nothing depends on the planner, so the 64 other runs are
the design v3 runs themselves (linked, not run again); the rerun checks this on the 20 runs (same actions up to the first
hand-over). Shorter step caps for the rerun (lost runs only use up the cap): 160 steps with one cube, 250 with two
(the longest runs without a hand-over: 151 and 135 steps, so they are not affected).

Same caps for every model: the success table counts a stable success only when the run finished within 160 / 250
steps. A run is identical up to any step whatever the cap, so applying the cap afterwards to the runs of the full-task
comparison (caps 250 / 400) gives what a run with the shorter cap would have given. Step and decision times pool the
steps before the cap; episode times are those of the stable successes within the cap (runs that are not cut).

    <test 9 venv>/bin/python cem300_analyse.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import analyse as an

HERE = Path(__file__).resolve().parent
C = HERE / "cem300"
OUT = C / "results"
CAPS = {"single": 160, "two": 250}
SYSTEMS = [("router", "Router alone", HERE / "runs" / "router"),
           ("adaptive", "Adaptive reasoning system, CEM 900 / top 90 (design v3)", HERE / "runs" / "adaptive"),
           ("adaptive300", "Adaptive reasoning system, CEM 300 / top 30 (upstream LeWM search)", C / "runs" / "adaptive"),
           ("continuous", "Continuous policy", HERE / "runs" / "continuous"),
           ("lewm", "LeWM + CEM", HERE / "runs" / "lewm"),
           ("fast_lewm", "Fast LeWM + CEM", HERE / "runs" / "fast_lewm")]
SETS = [("single_clean", "One cube, clean"), ("single_disturbed", "One cube, disturbed"), ("two_cube", "Two cubes")]


def q(x: list, p: float):
    return float(np.percentile(x, p)) if len(x) else None


def ms(v) -> str:
    return "-" if v is None else f"{1000 * v:,.1f}"


def sec(v, nd=1) -> str:
    return "-" if v is None else f"{v:,.{nd}f}"


def frac(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "-"


def load_run(folder: Path, sc: dict) -> dict | None:
    f = folder / sc["id"] / f"{sc['id']}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    s = d["summary"]
    cap = CAPS[sc["kind"]]
    cut = {"summary": s, "states": [x for x in d["states"] if not x.get("settle") and x.get("step", 0) < cap]}
    met = an.run_metrics(cut)
    ok = bool(s["stable_success"]) and int(s["steps"]) <= cap
    return {"ok": ok, "ok_own_cap": bool(s["stable_success"]), "steps": int(s["steps"]), "steps_cap": min(int(s["steps"]), cap),
            "wall": float(s["wall_seconds"]), "stop": s["stop_reason"], "step_s": met["step_seconds"], "dec_s": met["decision_seconds"],
            "plans_total": met["plans"], "plans": len(met["step_seconds"]["world_model_plan"]), "wm_steps": len(met["step_seconds"]["world_model"]),
            "first_hand_over": (s.get("gate") or {}).get("first_hand_over_step"),
            "max_steps": ((d.get("extra") or {}).get("comparison") or {}).get("max_steps"), "linked": (folder / sc["id"]).is_symlink()}


def prefix_check(sid: str) -> dict:
    """New CEM 300 run against the design v3 run: same router choices and actions up to the first hand-over."""
    rd = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
    old, new = rd(HERE / "runs" / "adaptive" / sid / "decisions.jsonl"), rd(C / "runs" / "adaptive" / sid / "decisions.jsonl")
    first = lambda r: next((x["step"] for x in r if x.get("branch") == "world_model"), None)  # noqa: E731
    k_old, k_new = first(old), first(new)
    k = min(v for v in (k_old, k_new, len(old), len(new)) if v is not None)
    same = all(o.get("action") == n.get("action") and (o.get("router") or {}).get("choice") == (n.get("router") or {}).get("choice")
               for o, n in zip(old[:k], new[:k]))
    return {"first_hand_over_old": k_old, "first_hand_over_new": k_new, "steps_compared": k, "prefix_identical": bool(same and k_old == k_new)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trivial = {r["scene"] for r in csv.DictReader(open(HERE / "results" / "runs.csv")) if r.get("trivial") == "True"}
    scenes = [sc for sc in json.loads((HERE / "scenes_v1.json").read_text())["scenes"] if sc["id"] not in trivial]
    sset = {sc["id"]: an.set_of(sc) for sc in scenes}
    runs = {m: {} for m, _, _ in SYSTEMS}
    for m, _, folder in SYSTEMS:
        for sc in scenes:
            r = load_run(folder, sc)
            if r is not None:
                runs[m][sc["id"]] = r
    rerun = sorted(k for k, v in runs["adaptive300"].items() if not v["linked"])
    handover = sorted(k for k, v in runs["adaptive"].items() if v["plans_total"])
    summary: dict = {"caps": CAPS, "rerun": rerun, "handover_scenes_v3": handover, "scenes": len(scenes)}
    L = ["# Adaptive reasoning system with the upstream LeWM CEM search (300 samples / top 30): results", "",
         "Every world-model planner of the comparison now uses the same CEM search: 300 samples, 30 iterations, top 30 (LeWM + CEM and fast LeWM "
         "+ CEM as in their original evaluations; the adaptive reasoning system's computed path here, instead of 900 / top 90 of design v3). "
         f"Step caps for every model in these tables: {CAPS['single']} steps with one cube, {CAPS['two']} with two (applied afterwards to the "
         "runs of the full-task comparison, which used 250 / 400; a run is identical up to any step whatever the cap).", ""]

    # what was run
    pc = {sid: prefix_check(sid) for sid in rerun}
    summary["prefix_check"] = pc
    L += ["## What was run", "",
          f"* Rerun with CEM 300: the {len(rerun)} scenes where design v3 handed over to the computed path ({len(handover)} in the full-task comparison"
          f"{'' if set(rerun) == set(handover) else '; NOT the same set: ' + ', '.join(sorted(set(rerun) ^ set(handover)))}).",
          f"* Same router choices and actions as the design v3 run up to the first hand-over, and the first hand-over at the same step: "
          f"{sum(v['prefix_identical'] for v in pc.values())} of {len(pc)}" + ("" if all(v["prefix_identical"] for v in pc.values()) else
                                                                               " (differing: " + ", ".join(k for k, v in pc.items() if not v["prefix_identical"]) + ")") + ".",
          f"* Not rerun (linked to the design v3 runs): {sum(v['linked'] for v in runs['adaptive300'].values())} runs without a hand-over; nothing in them "
          "depends on the planner, and the longest takes "
          f"{max(v['steps'] for v in runs['adaptive300'].values() if v['linked'])} steps (below both caps).", ""]

    # stable success, same caps
    L += ["## Stable success, same step caps for every model", "",
          "| System | " + " | ".join(n for _, n in SETS) + " | All | All, caps of the full-task comparison (250 / 400) |",
          "|---|" + "---|" * (len(SETS) + 2)]
    summary["success"] = {}
    for m, name, _ in SYSTEMS:
        r = runs[m]
        cells = [frac(sum(v["ok"] for k, v in r.items() if sset[k] == st), sum(1 for k in r if sset[k] == st)) for st, _ in SETS]
        own = frac(sum(v["ok_own_cap"] for v in r.values()), len(r)) if m != "adaptive300" else "not run"
        L.append(f"| {name} | " + " | ".join(cells) + f" | {frac(sum(v['ok'] for v in r.values()), len(r))} | {own} |")
        summary["success"][m] = {st: [sum(v["ok"] for k, v in r.items() if sset[k] == st), sum(1 for k in r if sset[k] == st)] for st, _ in SETS}
    lost_cap = {m: sorted(k for k, v in runs[m].items() if v["ok_own_cap"] and not v["ok"]) for m, _, _ in SYSTEMS if m != "adaptive300"}
    L.append("\nSuccesses of the full-task comparison that finish after the shorter cap (counted as failures above): " +
             "; ".join(f"{dict((a, b) for a, b, _ in SYSTEMS)[m]}: " + ", ".join(f"`{k}` ({runs[m][k]['steps']} steps)" for k in v) for m, v in lost_cap.items() if v) + ".")

    # hand-over scenes
    L += ["", f"## The {len(handover)} scenes with a hand-over", "",
          "| System | Stable successes | Lost (router alone succeeds, this system not) | Steps, mean over these scenes (capped) | World-model plans "
          "before the cap | Computed-path steps before the cap |", "|---|---|---|---|---|---|"]
    for m in ("router", "adaptive", "adaptive300"):
        r = [runs[m][k] for k in handover if k in runs[m]]
        lost = sum(1 for k in handover if k in runs[m] and runs["router"][k]["ok"] and not runs[m][k]["ok"])
        L.append(f"| {dict((a, b) for a, b, _ in SYSTEMS)[m]} | {sum(v['ok'] for v in r)}/{len(r)} | {lost if m != 'router' else '-'} | "
                 f"{sec(np.mean([v['steps_cap'] for v in r]))} | {sum(v['plans'] for v in r)} | {sum(v['wm_steps'] for v in r)} |")
    both = [k for k in handover if runs["adaptive"][k]["ok"] and runs["adaptive300"].get(k, {}).get("ok")]
    if both:
        L.append(f"\nScenes where both adaptive reasoning system versions succeed ({len(both)}): mean steps CEM 900 {sec(np.mean([runs['adaptive'][k]['steps'] for k in both]))}, "
                 f"CEM 300 {sec(np.mean([runs['adaptive300'][k]['steps'] for k in both]))}, router alone {sec(np.mean([runs['router'][k]['steps'] for k in both]))}.")
    L.append("\n| Scene | Router alone | CEM 900 (design v3) | CEM 300 |")
    L.append("|---|---|---|---|")
    def cell(v: dict, kind: str) -> str:
        if v["ok"]:
            out = f"success at {v['steps']}"
        elif v["steps"] > CAPS[kind]:                 # full-task comparison run that went on after the shorter cap
            out = f"not done by {CAPS[kind]} ({'success' if v['ok_own_cap'] else v['stop']} at {v['steps']} with the cap {v['max_steps'] or 'of v1'})"
        else:
            out = f"{v['stop']} at {v['steps']}"
        return out + (f", {v['plans']} plans" if v["plans"] else "")

    kind_of = {sc["id"]: sc["kind"] for sc in scenes}
    for k in handover:
        L.append(f"| `{k}` | {cell(runs['router'][k], kind_of[k])} | {cell(runs['adaptive'][k], kind_of[k])} | "
                 f"{cell(runs['adaptive300'][k], kind_of[k]) if k in runs['adaptive300'] else '-'} |")

    # timing
    L += ["", "## Time per step and per episode (same caps)", "",
          "Step time = decision + simulator step of the steps the model drives (steps before the cap); decision = the model part; episode time = "
          "stable successes within the cap only (those runs are not cut). Laptop GPU (RTX 2000 Ada, 8 GB), one job at a time.", "",
          "| System | Step mean / p50 / p95 (ms) | Decision mean (ms) | Steps per success | Episode time of successes, mean / p50 (s) |",
          "|---|---|---|---|---|"]
    summary["timing"] = {}
    for m, name, _ in SYSTEMS:
        r = runs[m]
        st = [x for v in r.values() for x in v["step_s"]["all"]]
        de = [x for v in r.values() for x in v["dec_s"]]
        okw = [v["wall"] for v in r.values() if v["ok"]]
        nok = sum(v["ok"] for v in r.values())
        sps = sum(v["steps_cap"] for v in r.values()) / nok if nok else None
        L.append(f"| {name} | {ms(np.mean(st))} / {ms(q(st, 50))} / {ms(q(st, 95))} | {ms(np.mean(de))} | {sec(sps)} | "
                 f"{sec(np.mean(okw) if okw else None)} / {sec(q(okw, 50))} |")
        summary["timing"][m] = {"step_mean": float(np.mean(st)), "step_p50": q(st, 50), "step_p95": q(st, 95), "decision_mean": float(np.mean(de)),
                                "steps_per_success": sps, "episode_success_mean": float(np.mean(okw)) if okw else None}
    L += ["", "Adaptive reasoning system, steps by kind:", "", "| Steps of | CEM 900: count, mean / p50 / p95 (ms) | CEM 300: count, mean / p50 / p95 (ms) |",
          "|---|---|---|"]
    for key, label in (("system1", "Router"), ("world_model_plan", "Computed path, planning steps (router + gate + CEM)"),
                       ("world_model_committed", "Computed path, committed steps of a plan")):
        cells = []
        for m in ("adaptive", "adaptive300"):
            x = [t for v in runs[m].values() for t in v["step_s"][key]]
            cells.append(f"{len(x)}, {ms(np.mean(x) if x else None)} / {ms(q(x, 50))} / {ms(q(x, 95))}")
            summary["timing"].setdefault(m, {})[key] = {"n": len(x), "mean": float(np.mean(x)) if x else None, "p50": q(x, 50), "p95": q(x, 95)}
        L.append(f"| {label} | " + " | ".join(cells) + " |")

    # replay, two cubes
    old_p, new_p = HERE / "replay" / "results" / "summary.json", C / "replay" / "results" / "summary.json"
    if old_p.exists() and new_p.exists():
        o, n = json.loads(old_p.read_text())["kinds"]["two"], json.loads(new_p.read_text())["kinds"]["two"]
        reuse_p = C / "replay" / "validation" / "reuse.json"
        reuse = json.loads(reuse_p.read_text()) if reuse_p.exists() else {"unchanged": [], "changed": []}
        L += ["", "## Short-task replay, two cubes", "",
              "Same procedure as `replay/` (README, \"Short-task replay evaluation\"), on the 25-step segments of the adaptive reasoning system's CEM 300 runs "
              f"(`cem300/replay`). {len(reuse['unchanged'])} tasks are the same as in `replay/` (same actions and physics states), so the world-model results "
              f"there are reused; {len(reuse['changed'])} tasks are new and were run. The goals are again the adaptive reasoning system's own states: a "
              "replay-based cost comparison, not a success benchmark. One cube: unchanged (the one-cube replay uses runs without a disturbance, which "
              "never hand over).", "",
              "| Measure | CEM 900 runs (`replay/`) | CEM 300 runs (`cem300/replay`) |", "|---|---|---|"]
        rows = [("Replay tasks", o["tasks"], n["tasks"]),
                ("Adaptive reasoning system: segments with a hand-over plan", o.get("integrated_total_by_handover", {}).get("with", {}).get("n", 0),
                 n.get("integrated_total_by_handover", {}).get("with", {}).get("n", 0)),
                ("Adaptive reasoning system: hand-over call, mean (s)", sec(o["integrated_handover_call"]["mean"], 2), sec(n["integrated_handover_call"]["mean"], 2)),
                ("Adaptive reasoning system: router call, mean (s)", sec(o["integrated_router_call"]["mean"], 3), sec(n["integrated_router_call"]["mean"], 3)),
                ("Adaptive reasoning system: total computation, first 25 steps, mean (s)", sec(o["integrated"]["total_first25"]["mean"], 2),
                 sec(n["integrated"]["total_first25"]["mean"], 2))]
        for s, label in (("lewm", "LeWM + CEM"), ("fast_lewm", "Fast LeWM + CEM")):
            rows.append((f"{label}: total computation, first 25 steps, mean (s)", sec(o[s]["total_first25"]["mean"], 2), sec(n[s]["total_first25"]["mean"], 2)))
            rows.append((f"Adaptive reasoning system / {label}", f"{o['integrated']['total_first25']['mean'] / o[s]['total_first25']['mean']:.1f} x",
                         f"{n['integrated']['total_first25']['mean'] / n[s]['total_first25']['mean']:.1f} x"))
            rows.append((f"{label}: replay goal within 50 steps (diagnostic)", f"{o[s]['attain']['r50']}/{o[s]['attain']['n']}",
                         f"{n[s]['attain']['r50']}/{n[s]['attain']['n']}"))
        L += [f"| {a} | {b} | {c} |" for a, b, c in rows]
        summary["replay_two"] = {"cem900": o, "cem300": n, "reuse": {k: len(v) for k, v in reuse.items()}}

    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with open(OUT / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "scene", "set", "stable_success_capped", "stable_success_own_cap", "steps", "stop", "plans", "world_model_steps", "wall_seconds", "linked"])
        for m, _, _ in SYSTEMS:
            for k, v in runs[m].items():
                w.writerow([m, k, sset[k], v["ok"], v["ok_own_cap"], v["steps"], v["stop"], v["plans"], v["wm_steps"], round(v["wall"], 2), v["linked"]])
    print("\n".join(L))


if __name__ == "__main__":
    main()
