#!/usr/bin/env python3
"""Extract from the round 3 rollouts the source templates of round 5: failure events and successful recoveries.

Reads every rollout JSON of ``4.training-round-3/runs/<split>/`` (read only), labels it with the non-overlapping windows
of ``labels_v5.py`` and extracts, per rollout:

* **failure templates**: one per run of consecutive positive windows with one mechanism. The mechanism is assigned by
  a fixed rule on the stored states of the event (``mechanism_of``), never by inspection, so the same rule classifies the
  held-out splits without anybody reading them;
* **recovery templates**: an injection, a hold loss or an empty close of a router-driven rollout that is followed by
  progress with no positive window in between.

Every template carries its source rollout, split, episodes, scene kind, yaw option, category (one of the seven phases),
mechanism, the injections that preceded it and the geometry at its first step (offsets, heights, closure, yaw). A
template inherits the split of its source episodes: the episode pools of round 1 and the final pool of round 3 are
disjoint, so no template crosses a split.

Outputs (``templates/``): ``source_templates.json`` (all splits, machine-readable, the input of the variant manifest),
``source_templates.md`` (per-split counts for all splits; the per-template listing covers the development splits train
and val only: test and final templates are selected by the rule and are not listed for reading) and
``baseline_coverage.json`` (problem-containing and successful trajectories per category under the round 5 labels).

    .venv/bin/python 6.training-round-5/mine_templates.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels_v5 as l5  # noqa: E402

lv = l5.lv
ROUND3_RUNS = HERE.parent / "4.training-round-3" / "runs"
SPLITS = ["train", "val", "test", "final"]
DEVELOPMENT = ("train", "val")
INJECTION_CATEGORY = {"early_close": "above_cube_positioning", "offcentre_close": "grasping", "repeated_close": "grasping",
                      "nudge_cube": "approaching", "drop": "carrying", "target_offset": "placement", "descent_drift": "placement"}


def geometry(e: dict, m: dict) -> dict:
    """The numbers a variant is built around: offsets in cm, angles in degrees, read at the first step of the event."""
    crg, trg = e["cube_rel_gripper"], e["target_rel_gripper"]
    return {"fingers": e["router"]["fingers"], "held": m["held"], "closure": round(m["closure"], 2),
            "gripper_height_cm": round(100 * m["gz"], 1), "cube_height_cm": round(100 * m["cube_z"], 1),
            "cube_offset_xy_cm": round(100 * m["dxy_cube"], 1), "cube_offset_z_cm": round(100 * m["dz_cube"], 1),
            "cube_azimuth_deg": round(math.degrees(crg["azimuth"]), 0),
            "target_offset_xy_cm": round(100 * m["dxy_target"], 1), "target_azimuth_deg": round(math.degrees(trg["azimuth"]), 0),
            "yaw_rel_sym_deg": e["router"].get("yaw_rel_sym_deg")}


def mechanism_of(first: l5.Window, span: range, states: list, tr: l5.Trace) -> str:
    """A fixed rule on the stored states of a positive event; the names are the mechanisms of the README table."""
    if first.error_type:
        return first.error_type
    ms = [tr.ms[i] for i in span]
    stages = [lv.stage_of(m) for m in ms]
    held = sum(m["held"] for m in ms) / len(ms)
    if first.category == l5.AFTER_COMPLETION:
        return "continues_after_completion"
    if held >= 0.5:
        if 5 in stages and 3 in stages:
            return "descent_band_oscillation"
        top = Counter(stages).most_common(1)[0][0]
        return {3: "lift_no_progress", 4: "carry_no_progress", 5: "descent_no_progress", 6: "release_no_progress"}.get(top, "held_no_progress")
    fingers = [states[i]["router"]["fingers"] for i in span]
    closing = [m["closure"] for m, f in zip(ms, fingers) if f == "closing"]
    if len(closing) >= len(ms) / 2 and max(closing) - min(closing) < 0.03:
        return "wedged_close"
    if tr.attempts[span[-1]] - tr.attempts[span[0]] >= 1 or "closed_empty" in fingers:
        return "repeated_empty_close"
    c0, c1 = states[span[0]]["cube"]["position_xyz"], states[span[-1]]["cube"]["position_xyz"]
    if math.hypot(c1[0] - c0[0], c1[1] - c0[1]) > 0.01:
        return "approach_pushes_cube"
    return "positioning_no_progress" if 1 in stages or 2 in stages else "approach_no_progress"


def templates_of(run: dict, p: l5.Params) -> tuple[list[dict], list[l5.Window], dict]:
    states = run["states"]
    windows, meta = l5.label_windows(run, p)
    tr = l5.trace_of(run, p)
    spec, s = run["spec"], run["summary"]
    base = {"source_rollout": run["id"], "split": spec["split"], "kind": run["scene"], "episodes": spec["episodes"], "yaw": run.get("yaw_option"),
            "driver": run["driver"], "source_plan": spec.get("plan", []), "source_severity": spec.get("severity"),
            "source_stop": s["stop_reason"], "source_stable": bool(s.get("stable_success"))}
    injections = s.get("injections_actual", [])
    out: list[dict] = []

    def preceding(step: int) -> list[dict]:
        return [{k: v for k, v in x.items() if k not in ("severity", "kind")} for x in injections if 0 <= step - x["step"] <= 40]

    # failure templates: runs of consecutive positive windows with one mechanism
    event: list[l5.Window] = []
    events: list[tuple[str, list[l5.Window]]] = []
    for w in windows + [None]:
        mech = None
        if w is not None and w.label == 1:
            mech = mechanism_of(w, range(w.index, w.index + w.length), states, tr)
        contiguous = bool(event) and w is not None and w.index == event[-1].index + event[-1].length
        if event and (mech is None or mech != events[-1][0] or not contiguous):
            event = []
        if mech is not None:
            if not event:
                events.append((mech, event))
            event.append(w)
    for mech, ws in events:
        first = ws[0]
        out.append({**base, "type": "failure", "mechanism": mech, "category": first.category, "reason_class": first.reason_class,
                    "step": first.step, "windows": len(ws), "steps": sum(w.length for w in ws),
                    "steps_to_progress": ws[-1].steps_to_progress if first.reason_class != "immediate_error" else None,
                    "slow_recovery": int(any(w.slow_recovery for w in ws)), "injections_before": preceding(first.step),
                    "geometry": geometry(states[first.index], tr.ms[first.index])})

    # recovery templates (router continuation only): a disturbance followed by progress with no positive window
    if run["driver"] == "router":
        positives = [w.index for w in windows if w.label == 1]

        def clean_recovery(i0: int) -> int | None:
            """Steps from i0 to the first state above the stage before the disturbance, when no positive window lies between."""
            before = tr.gs[max(0, i0 - 1)]
            t = next((t for t in range(i0 + 1, tr.last_live + 1) if tr.gs[t] > before), None)
            if t is None or any(i0 <= q <= t for q in positives):
                return None
            return t - i0

        index_of_step = {e["step"]: i for i, e in enumerate(states) if not e.get("settle")}
        for x in injections:
            i0 = index_of_step.get(x["step"])
            n = None if i0 is None else clean_recovery(i0)
            if n is not None:
                out.append({**base, "type": "recovery", "mechanism": f"recovery_after:{x['name']}", "category": INJECTION_CATEGORY[x["name"]],
                            "step": x["step"], "steps_to_recover": n, "injection": {k: v for k, v in x.items() if k != "kind"},
                            "geometry": geometry(states[i0], tr.ms[i0])})
        injected = {index_of_step.get(x["step"], -99) + d for x in injections for d in range(0, x.get("steps", 1) + 4)}
        for i in range(1, tr.last_live + 1):
            if tr.losses[i] > tr.losses[i - 1] and i not in injected and tr.kinds[i - 1] == "router":
                n = clean_recovery(i)
                if n is not None:
                    out.append({**base, "type": "recovery", "mechanism": "recovery_after:hold_loss", "category": l5.category_of(tr.gs[i - 1]),
                                "step": states[i]["step"], "steps_to_recover": n, "geometry": geometry(states[i - 1], tr.ms[i - 1])})
    return out, windows, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=ROUND3_RUNS)
    parser.add_argument("--out-dir", type=Path, default=HERE / "templates")
    parser.add_argument("--window", type=int, default=l5.Params.window)
    args = parser.parse_args()
    p = l5.Params(window=args.window)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    templates: list[dict] = []
    per_rollout: list[dict] = []
    window_rows: list[dict] = []
    for split in SPLITS:
        for path in sorted((args.runs_dir / split).glob("*/*.json")):
            run = json.loads(path.read_text())
            ts, windows, meta = templates_of(run, p)
            templates += ts
            per_rollout.append({"id": run["id"], "split": split, "kind": run["scene"], "episodes": run["spec"]["episodes"], "driver": run["driver"],
                                "plan": run["spec"].get("plan_name"), **{k: meta[k] for k in ("stop_reason", "stable_success", "n_windows", "n_positive",
                                                                                               "n_negative", "n_masked", "n_immediate_error", "n_prolonged",
                                                                                               "n_slow_recovery", "problem_categories", "error_types")}})
            window_rows += [{"rollout": run["id"], "split": split, **w.row()} for w in windows]
    for n, t in enumerate(templates):
        t["template_id"] = f"src-{t['split']}-{n:04d}"

    # coverage under the round 5 labels: trajectories, not rows
    router_driven = [r for r in per_rollout if r["driver"] == "router"]
    coverage: dict = {}
    for split in SPLITS:
        rs = [r for r in router_driven if r["split"] == split]
        ws = [w for w in window_rows if w["split"] == split]
        cov = {"router_driven_rollouts": len(rs), "problem_containing": sum(r["n_positive"] > 0 for r in rs),
               "without_problem": sum(r["n_positive"] == 0 for r in rs), "windows": len(ws),
               "positive_windows": sum(w["label"] == 1 for w in ws), "negative_windows": sum(w["label"] == 0 for w in ws),
               "masked_windows": sum(w["mask"] for w in ws), "immediate_error_windows": dict(Counter(w["error_type"] for w in ws if w["error_type"])),
               "prolonged_windows": sum(w["reason_class"] == "prolonged_no_progress" for w in ws),
               "slow_recovery_windows": sum(w["slow_recovery"] for w in ws), "per_category": {}}
        for c in l5.CATEGORIES + [l5.AFTER_COMPLETION]:
            fam = [t for t in templates if t["split"] == split and t["category"] == c]
            neg_rollouts = {w["rollout"] for w in ws if w["label"] == 0 and w["category"] == c}
            pos_rollouts = {w["rollout"] for w in ws if w["label"] == 1 and w["category"] == c}
            cov["per_category"][c] = {
                "problem_trajectories": len(pos_rollouts), "positive_windows": sum(w["label"] == 1 and w["category"] == c for w in ws),
                "trajectories_with_negative_window": len(neg_rollouts), "negative_windows": sum(w["label"] == 0 and w["category"] == c for w in ws),
                "failure_templates": sum(t["type"] == "failure" for t in fam), "recovery_templates": sum(t["type"] == "recovery" for t in fam),
                "failure_source_episodes": len({tuple(t["episodes"]) for t in fam if t["type"] == "failure"}),
                "mechanisms": dict(Counter(t["mechanism"] for t in fam if t["type"] == "failure"))}
        coverage[split] = cov

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    record = {"generated": stamp, "label_params": p.record(), "runs_dir": str(args.runs_dir), "rollouts": len(per_rollout),
              "templates": templates}
    (args.out_dir / "source_templates.json").write_text(json.dumps(record, indent=1))
    (args.out_dir / "baseline_coverage.json").write_text(json.dumps({"generated": stamp, "label_params": p.record(), "coverage": coverage,
                                                                      "rollouts": per_rollout}, indent=1))

    # the readable report
    L: list[str] = [f"# Source templates mined from the round 3 rollouts ({stamp})", "",
                    f"Label specification {l5.LABEL_SPEC_VERSION}, window {p.window} steps. Written by `mine_templates.py`; counts are trajectories and",
                    "windows, not per-step rows. Mechanisms are assigned by the fixed rule `mechanism_of`.", "",
                    "## Trajectories and windows per split (router-driven rollouts)", "",
                    "| Split | Router-driven rollouts | Problem-containing | Without a problem | Windows | Positive | Negative | Masked | Prolonged | Immediate errors | Slow recoveries |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        c = coverage[split]
        L.append(f"| {split} | {c['router_driven_rollouts']} | {c['problem_containing']} | {c['without_problem']} | {c['windows']} | {c['positive_windows']} | "
                 f"{c['negative_windows']} | {c['masked_windows']} | {c['prolonged_windows']} | {sum(c['immediate_error_windows'].values())} | {c['slow_recovery_windows']} |")
    L += ["", "## Problem-containing trajectories per category (target: 30 to 50 train, 10 each for val, test, final)", "",
          "Each cell: problem-containing trajectories / distinct failure templates / distinct source episodes (or episode pairs).", "",
          "| Category | train | val | test | final |", "|---|---|---|---|---|"]
    for c in l5.CATEGORIES + [l5.AFTER_COMPLETION]:
        cells = [coverage[s]["per_category"][c] for s in SPLITS]
        L.append(f"| {c} | " + " | ".join(f"{x['problem_trajectories']} / {x['failure_templates']} / {x['failure_source_episodes']}" for x in cells) + " |")
    L += ["", "## Recovery templates per category (a disturbance followed by progress, no positive window in between)", "",
          "| Category | train | val | test | final |", "|---|---|---|---|---|"]
    for c in l5.CATEGORIES:
        L.append(f"| {c} | " + " | ".join(str(coverage[s]["per_category"][c]["recovery_templates"]) for s in SPLITS) + " |")
    L += ["", "## Failure mechanisms per split (templates)", "", "| Mechanism | Category of most templates | train | val | test | final |", "|---|---|---|---|---|---|"]
    fails = [t for t in templates if t["type"] == "failure"]
    for mech, _ in Counter(t["mechanism"] for t in fails).most_common():
        cat = Counter(t["category"] for t in fails if t["mechanism"] == mech).most_common(1)[0][0]
        L.append(f"| {mech} | {cat} | " + " | ".join(str(sum(t["mechanism"] == mech and t["split"] == s for t in fails)) for s in SPLITS) + " |")
    L += ["", "## Immediate error windows per split", "", "| Type | train | val | test | final |", "|---|---|---|---|---|"]
    for et in l5.ERROR_TYPES:
        L.append(f"| {et} | " + " | ".join(str(coverage[s]["immediate_error_windows"].get(et, 0)) for s in SPLITS) + " |")
    L += ["", "## Failure templates of the development splits (train, val)", "",
          "| Template | Source | Scene | Episodes | Yaw | Category | Mechanism | Step | Windows | Progress resumes after | Injections before (name@step) | Geometry at the first step |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in fails:
        if t["split"] not in DEVELOPMENT:
            continue
        g = t["geometry"]
        geo = (f"{g['fingers']}, gripper {g['gripper_height_cm']} cm, cube offset {g['cube_offset_xy_cm']} / {g['cube_offset_z_cm']} cm, "
               f"target offset {g['target_offset_xy_cm']} cm, yaw {g['yaw_rel_sym_deg']}")
        rec = "-" if t["steps_to_progress"] is None else ("never" if t["steps_to_progress"] < 0 else f"{t['steps_to_progress']} steps")
        L.append(f"| {t['template_id']} | {t['source_rollout']} | {t['kind']} | {'-'.join(map(str, t['episodes']))} | {t['yaw']} | {t['category']} | {t['mechanism']} | "
                 f"{t['step']} | {t['windows']} | {rec} | {', '.join(f'{x['name']}@{x['step']}' for x in t['injections_before']) or '-'} | {geo} |")
    slow = [w for w in window_rows if w["slow_recovery"] and w["split"] in DEVELOPMENT]
    L += ["", "## Slow recoveries of the development splits (positive windows followed by progress within "
          f"{p.slow_recovery_steps} steps of their start)", "", "| Rollout | Step | Category | Progress resumes after |", "|---|---|---|---|"]
    L += [f"| {w['rollout']} | {w['step']} | {w['category']} | {w['steps_to_progress']} steps |" for w in slow]
    rec_dev = [t for t in templates if t["type"] == "recovery" and t["split"] in DEVELOPMENT]
    L += ["", "## Recovery templates of the development splits: counts by mechanism", "", "| Mechanism | Templates | Distinct episodes | Median steps to recover |", "|---|---|---|---|"]
    for mech, n in Counter(t["mechanism"] for t in rec_dev).most_common():
        ts = [t for t in rec_dev if t["mechanism"] == mech]
        L.append(f"| {mech} | {n} | {len({tuple(t['episodes']) for t in ts})} | {int(np.median([t['steps_to_recover'] for t in ts]))} |")
    (args.out_dir / "source_templates.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[: L.index("## Failure templates of the development splits (train, val)")]))
    print(f"wrote {args.out_dir / 'source_templates.json'} ({len(templates)} templates: {len(fails)} failure, {len(templates) - len(fails)} recovery), "
          "source_templates.md, baseline_coverage.json")


if __name__ == "__main__":
    main()
