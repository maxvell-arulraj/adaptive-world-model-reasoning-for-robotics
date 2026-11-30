"""Summarize continuous-policy replay diagnostics and six two-cube pilot episodes."""

import csv
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
OUT = BASE / "continuous_probe"


def fraction(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)"


def main():
    lines = ["# Continuous policy: replay and two-cube episode checks", "",
             "The unchanged MLP uses the shared rules to select the active cube and its placement target. "
             "No two-cube training or retraining was performed. The policy does not receive the replay goal image "
             "or the stored intermediate goal state. Replay attainment measures whether the normal placement "
             "trajectory passes through the adaptive reasoning system's recorded goal, not independent goal-conditioned success.", "",
             "## Replay diagnostics", "",
             "Budget: 50 steps; the same goal checks as the planner replay evaluation: every cube and the gripper "
             "within 4 cm of the recorded goal, opening within 0.2; yaw is not checked. Goals are 25 steps ahead "
             "in the adaptive reasoning system's recordings. One continuous-policy checkpoint (training seed 0) is used.", "",
             "| Scene set | System | Goal within 25 steps | Goal within 50 steps |",
             "|---|---|---|---|"]
    exported, aggregates = [], {}
    for kind, replay, folder in [("single", BASE / "replay", OUT / "replay_single"),
                                  ("two", BASE / "cem300/replay", OUT / "replay_two")]:
        metadata = [task for task in json.loads((replay / "tasks.json").read_text())["tasks"]
                    if not task["excluded"] and task["kind"] == kind]
        records = []
        for task in metadata:
            path = folder / (task["id"].replace("@", "_") + ".json")
            result = json.loads(path.read_text())
            assert result["task"] == task["id"] and all(result["checks"].values())
            assert len(result["steps"]) == 50
            hits = [row["step"] for row in result["steps"] if row["goal_check"]["reached"]]
            assert result["first_reach"] == (min(hits) if hits else None)
            records.append(result)
            exported.append({"task": task["id"], "kind": kind, "scene": task["scene"],
                             "handled_cube": task["handled_cube_major"],
                             "reached_25": result["reached_25"], "reached_50": result["reached_50"],
                             "first_reach": result["first_reach"],
                             "compute_first25_s": result["timing"]["compute_first25_s"],
                             "start_physics_equal": result["start_check"]["state_equal"],
                             "start_frame_match": result["start_check"]["frame_ok"]})
        count = len(records)
        counts = [sum(result[key] for result in records) for key in ("reached_25", "reached_50")]
        lines.append(f"| {kind} | Continuous policy | {fraction(counts[0], count)} | {fraction(counts[1], count)} |")
        with (replay / "results/tasks.csv").open() as stream:
            baseline = list(csv.DictReader(stream))
        for system, label in [("lewm", "LeWM+CEM"), ("fast_lewm", "Fast LeWM+CEM")]:
            selected = [row for row in baseline if row["kind"] == kind and row["system"] == system]
            assert {row["task"] for row in selected} == {task["id"] for task in metadata}
            values = [sum(row[key] == "True" for row in selected) for key in ("reached_25", "reached_50")]
            lines.append(f"| {kind} | {label} | {fraction(values[0], count)} | {fraction(values[1], count)} |")
        aggregates[kind] = {"tasks": count, "reached_25": counts[0], "reached_50": counts[1],
                            "physics_start_checks_passed": sum(result["start_check"]["state_equal"] for result in records),
                            "physics_goal_checks_passed": sum(result["reference_goal_check"]["state_equal"] for result in records),
                            "rendered_start_checks_passed": sum(result["start_check"]["frame_ok"] for result in records),
                            "mean_computation_first25_s": mean(result["timing"]["compute_first25_s"] for result in records)}
    lines += ["", "Adaptive reasoning system replay attainment is 100% by construction and is not an independent success result.", "",
              "## Two-cube full-episode pilot", "",
              "Six scenes were selected at evenly spaced indices in the 24-scene manifest, without using outcomes. "
              "The original comparison loop, cube-selection rules and stable-completion check were retained, with a 250-step cap.", "",
              "| Scene | Stable completion | Steps | Stop reason |", "|---|---|---|---|"]
    pilot = []
    for scene in json.loads((OUT / "pilot_scenes.json").read_text())["scenes"]:
        sid = scene["id"]
        result = json.loads((OUT / "episodes/continuous" / sid / f"{sid}.json").read_text())["summary"]
        pilot.append({"scene": sid, "stable_success": result["stable_success"], "steps": result["steps"], "stop": result["stop_reason"]})
        lines.append(f"| {sid} | {result['stable_success']} | {result['steps']} | {result['stop_reason']} |")
    lines += ["", f"Stable completion: {fraction(sum(row['stable_success'] for row in pilot), len(pilot))}.", "",
              "## Interpretation and checks", "",
              "- Both replay start physics and the adaptive reasoning system's reference goal physics are checked exactly for every task.",
              "- Current rendering differs from the stored frames; images are not policy inputs. The mismatch is retained in each result.",
              "- Unused pixel observations are skipped during replay simulation. Two pilot tasks produced identical actions and physical positions with and without this optimization.",
              "- The NVIDIA driver was unavailable during this run. New CPU inference and simulation timings are retained separately and must not replace or be directly pooled with the earlier GPU-session timings.",
              "- Low replay attainment can reflect a different valid trajectory or the absence of an intermediate-goal input; it does not imply failure of the full placement task.",
              "- The continuous policy receives structured state values and the selected cube's placement target; the planners receive rendered images and a replay goal image. These are comparisons of systems with different input interfaces.",
              "- The six-scene pilot is small and the replay windows share source episodes. Neither result establishes general two-object planning without the shared cube-selection rules."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps({"replay": aggregates, "episodes": pilot}, indent=2) + "\n")
    with (OUT / "replay_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
