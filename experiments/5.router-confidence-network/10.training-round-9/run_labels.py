#!/usr/bin/env python3
"""One label per run, success and failure cases alike, for error analysis by kind of grasp and by setup.

Every run (round 3 rollouts, round 5, 7, 8 and 9 variants) gets one row: what was done to it (setup family, kind of bad
grasp, strength, scene, handled cube, repeats), what the robot did (grasp tries, failed grasps and their kinds, retry
chains, task finished) and how the round 6 detectors and labels v5.0 read it (problematic fast and slow, acceptable,
unclear and masked grasp-retry windows, error types). The **run label** sums it up:

| Run label | Meaning |
|---|---|
| ``invalid_setup`` | the setup never handed the scene to the router (no sample) |
| ``no_failed_grasp`` | every grasp try worked |
| ``recovered`` | at least one failed grasp, no true-failure window: the retries worked |
| ``true_failure_fast`` | at least one true-failure window, all of them immediate errors (cube pushed, slip, ...) |
| ``true_failure_slow`` | at least one slow-failure window (a whole window without progress) |

``task_finished`` is a separate column: a run can hold a true failure and still finish the task.

Test and held-out runs are labelled only with ``--open-held-out`` (their outcomes are never listed before the sets
are opened). Outputs: ``labels/run_labels_<name>.csv`` and ``.json``, and ``labels/summary_<name>.md`` (true-failure
rates per kind of grasp, per setup, per strength, and the scenes with the most true failures).

Round 9 copy of ``9.training-round-8/run_labels.py``: the same labels and taxonomy, over the round 9 runs too
(``sources_v9``), written to the round 9 ``labels/`` folder.

    .venv/bin/python 10.training-round-9/run_labels.py --name development --splits train val
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "9.training-round-8"))
sys.path.insert(0, str(HERE.parent / "8.training-round-7"))
sys.path.insert(0, str(HERE.parent / "7.training-round-6"))
import families_v7 as f7  # noqa: E402
import families_v8 as f8  # noqa: E402
import mechanisms_v6 as mv  # noqa: E402
import sources_v9 as sv  # noqa: E402

l5 = mv.l5
DEVELOPMENT = ("train", "val")

# kind of bad grasp of every setup family (round 3 plans are mapped below)
GRASP_TYPE = {
    "pad_edge_grasp": "pad_edge", "pad_edge_grasp_stack": "pad_edge", "nudge_at_close": "pad_edge", "nudge_repeat": "pad_edge",
    "nudge_repeat_stack": "pad_edge",
    "corner_grasp": "twist", "corner_grasp_stack": "twist", "wedged_close": "twist",
    "edge_twist_grasp": "twist_and_pad_edge", "edge_twist_repeat": "twist_and_pad_edge", "edge_twist_repeat_stack": "twist_and_pad_edge",
    "weak_grasp_carry": "twist_and_pad_edge",
    "high_grasp": "height", "weak_grasp_lift": "height", "early_close": "height", "low_close_approach": "height",
    "offcentre_close": "off_centre", "offcentre_grasp_carry": "off_centre", "band_edge_descent": "off_centre", "descent_onto_cube_edge": "off_centre",
    "shift_during_descent": "cube_moved_before_close", "cube_moves_during_approach": "cube_moved_before_close",
    "drop_during_carry": "regrasp_after_drop", "stack_release_offset": "regrasp_after_drop", "loosened_grip_lift": "regrasp_after_drop",
    "interrupted_release": "regrasp_after_drop",
    "repeated_closes": "repeated_closes",
    "mixed_repeat": "mixed", "mixed_repeat_stack": "mixed", "mixed_repeat_first": "mixed",
    "nominal_first": "none", "nominal_stack": "none", "nominal_single": "none",
    "start_positions": "approach", "low_sideways_approach": "approach",
    # trial 2 and trial 3 setups
    "twist_edge_strong": "twist_and_pad_edge", "twist_edge_router_close": "twist_and_pad_edge", "twist_nudge_at_close": "twist_and_pad_edge",
    "twist_edge_strong_stack": "twist_and_pad_edge", "twist_edge_strong_first": "twist_and_pad_edge",
    "twist_edge_router_close_stack": "twist_and_pad_edge", "slip_grasp": "twist_and_pad_edge",
    "high_router_close_first": "height", "high_router_close_stack": "height",
}
ROUND3_TYPE = {"control": "none", "drop": "regrasp_after_drop", "repeated_close": "repeated_closes"}
DESCRIPTION = {**{k: v[3] for k, v in f7.FAMILIES.items()}, **{k: v[5] for k, v in f8.FAMILIES.items()},
               "weak_grasp_lift": "fingers close high on the cube, then the lift", "wedged_close": "twisted gripper wedged on the cube",
               "repeated_closes": "scripted close and open cycles at the cube", "loosened_grip_lift": "the grip opens a little during the lift",
               "weak_grasp_carry": "weak grasp (twist and pad edge), then a jolt during the carry",
               "shift_during_descent": "cube shifted while the gripper descends", "cube_moves_during_approach": "cube shifted during the approach",
               "offcentre_grasp_carry": "off-centre grasp, then the carry", "band_edge_descent": "descent at the edge of the grasp band",
               "descent_onto_cube_edge": "descent onto the edge of the cube", "low_close_approach": "low approach close to the cube",
               "interrupted_release": "release interrupted at the target", "start_positions": "unusual start position",
               "low_sideways_approach": "low sideways approach"}


def grasp_type(generator: str) -> str:
    if generator.startswith("round3:"):
        plans = generator.split(":", 1)[1].split("+")
        kinds = sorted({ROUND3_TYPE.get(p, "round3_other") for p in plans})
        return "+".join(kinds)
    return GRASP_TYPE.get(generator, "not_grasping")


def label_run(run: dict, d: dict) -> dict:
    spec, s = run["spec"], run["summary"]
    params = spec.get("params", {}) or {}
    row = {"id": d["id"], "split": d["split"], "round": d.get("round"), "manifest": d["manifest"], "purpose": d.get("purpose", "dataset"),
           "origin": d["origin"], "setup": d["generator"], "grasp_type": grasp_type(d["generator"]),
           "setup_description": DESCRIPTION.get(d["generator"], ""), "level": spec.get("level", ""), "yaw_option": run.get("yaw_option", spec.get("yaw", "")),
           "scene_kind": run["scene"], "scene": "-".join(str(e) for e in spec["episodes"]), "source_family": d["source_family"],
           "repeats": params.get("repeats", ""), "synthetic_layout": bool(spec.get("layout")),
           "setup_valid": bool(s.get("setup_valid", run.get("driver") == "router")), "stop_reason": s.get("stop_reason", ""),
           "task_finished": bool(s.get("stable_success")), "router_steps": s.get("router_steps", s.get("judged_steps", ""))}
    if not row["setup_valid"]:
        row["run_label"] = "invalid_setup"
        return row
    lp, p = l5.Params(), mv.Params()
    tr = l5.trace_of(run, lp)
    att = mv.attempts_of(run, tr)
    failed = [a for a in att if not a.success and a.failure]
    chains = mv.chains_of(att, p)
    ws, _ = l5.label_windows(run, lp)
    tags, _ = mv.tag_windows(run, ws, p, lp)
    roles = Counter()
    errors = Counter()
    for w, t in zip(ws, tags):
        if t.mechanism != "grasp_retry":
            continue
        if t.role == "problematic":
            roles["problem_slow" if w.reason_class == "prolonged_no_progress" else "problem_fast"] += 1
            if w.error_type:
                errors[w.error_type] += 1
        else:
            roles[t.role] += 1
    row.update({"grasp_tries": len(att), "failed_grasps": len(failed), "failure_kinds": ";".join(f"{k}:{v}" for k, v in sorted(Counter(a.failure for a in failed).items())),
                "retry_chains": len(chains), "longest_chain": max((len(c.attempts) for c in chains), default=0),
                "unrecovered_chains": sum(not c.recovered for c in chains),
                "windows_problem_fast": roles["problem_fast"], "windows_problem_slow": roles["problem_slow"], "windows_acceptable": roles["acceptable"],
                "windows_unclear": roles["ambiguous"], "windows_masked": roles["masked"],
                "error_types": ";".join(f"{k}:{v}" for k, v in sorted(errors.items()))})
    row["run_label"] = ("true_failure_slow" if roles["problem_slow"] else "true_failure_fast" if roles["problem_fast"]
                        else "recovered" if failed else "no_failed_grasp")
    return row


LABELS = ("no_failed_grasp", "recovered", "true_failure_fast", "true_failure_slow")


def rate_table(rows: list[dict], key: str, min_runs: int, title: str) -> list[str]:
    groups = defaultdict(list)
    for r in rows:
        if r["setup_valid"]:
            groups[r[key]].append(r)
    L = [f"### {title}", "", f"| {key} | Valid runs | No failed grasp | Recovered | True failure, fast | True failure, slow | "
         "Runs with a true failure | Task not finished | Problem windows per run | Slow-failure windows per run |", "|---|" + "---|" * 9]
    order = sorted(groups, key=lambda g: -sum(r["run_label"].startswith("true") for r in groups[g]) / len(groups[g]))
    for g in order:
        rs = groups[g]
        if len(rs) < min_runs:
            continue
        n, c = len(rs), Counter(r["run_label"] for r in rs)
        tf = c["true_failure_fast"] + c["true_failure_slow"]
        L.append(f"| {g} | {n} | " + " | ".join(f"{c[k] / n:.0%}" for k in LABELS) + f" | **{tf / n:.0%}** | {sum(not r['task_finished'] for r in rs) / n:.0%} | "
                 f"{sum(r['windows_problem_fast'] + r['windows_problem_slow'] for r in rs) / n:.2f} | {sum(r['windows_problem_slow'] for r in rs) / n:.2f} |")
    return L + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="development")
    parser.add_argument("--splits", nargs="+", default=list(DEVELOPMENT))
    parser.add_argument("--open-held-out", action="store_true", help="allow the test and held-out splits (only when they are opened)")
    args = parser.parse_args()
    closed = [s for s in args.splits if s not in DEVELOPMENT]
    if closed and not args.open_held_out:
        parser.error(f"{closed} are closed: their runs are labelled only with --open-held-out")
    split_map = sv.load_split_map(sv.SPLIT_MAP_NAME)
    rows = []
    for src in sv.sources(args.splits, include_setup_check=True):
        run = json.loads(src.path.read_text())
        if src.manifest == "round3" and run["driver"] != "router":
            continue
        d = sv.describe(run, src, split_map)
        if d["split"] not in args.splits:
            continue
        d["round"] = 3 if src.manifest == "round3" else src.round
        d["purpose"] = sv.purpose(src.manifest) if src.manifest[:3] in ("r8_", "r9_") else "dataset"
        rows.append(label_run(run, d))
    out = HERE / "labels"
    out.mkdir(exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (out / f"run_labels_{args.name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (out / f"run_labels_{args.name}.json").write_text(json.dumps(rows, indent=1))

    valid = [r for r in rows if r["setup_valid"]]
    grasp = [r for r in valid if r["grasp_type"] not in ("not_grasping", "approach")]
    L = [f"# Run labels `{args.name}` (splits {', '.join(args.splits)})", "",
         f"{len(rows)} runs ({len(valid)} with a valid setup); run labels: {dict(Counter(r['run_label'] for r in rows))}. "
         "Round 6 detectors and labels v5.0, unchanged. A true failure is a run with at least one problematic grasp-retry window.", ""]
    L += rate_table(valid, "grasp_type", 1, "Per kind of bad grasp (all valid runs)")
    L += rate_table(grasp, "setup", 5, "Per setup (grasp setups with five or more valid runs)")
    for r in grasp:
        r["setup_level"] = f"{r['setup']} / {r['level'] or '-'}"
    L += rate_table(grasp, "setup_level", 8, "Per setup and strength (eight or more valid runs)")
    for r in grasp:
        r["round_setup"] = f"round {r['round']}: {r['setup']}"
    L += rate_table(grasp, "round_setup", 8, "Per round and setup (eight or more valid runs)")
    by_scene = defaultdict(list)
    for r in grasp:
        by_scene[r["scene"]].append(r)
    hard = sorted(by_scene, key=lambda s: (-sum(r["run_label"].startswith("true") for r in by_scene[s]), s))[:15]
    L += ["### Scenes with the most true-failure runs (grasp setups)", "", "| Scene | Split | Valid runs | True-failure runs | Setups with a true failure |", "|---|---|---|---|---|"]
    for s in hard:
        rs = by_scene[s]
        L.append(f"| {s} | {rs[0]['split']} | {len(rs)} | {sum(r['run_label'].startswith('true') for r in rs)} | "
                 f"{', '.join(sorted({r['setup'] for r in rs if r['run_label'].startswith('true')}))} |")
    tf_runs = [r for r in grasp if r["run_label"].startswith("true")]
    top = Counter(r["scene"] for r in tf_runs)
    share10 = sum(n for _, n in top.most_common(10)) / max(1, len(tf_runs))
    L += ["", f"The 10 scenes with the most true-failure runs hold {share10:.0%} of the {len(tf_runs)} true-failure runs "
          f"({len(by_scene)} scenes with grasp setups)."]
    (out / f"summary_{args.name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
