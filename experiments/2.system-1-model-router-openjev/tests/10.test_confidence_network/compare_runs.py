"""Tabulate the runs of test 10: one markdown table per setup, from the summary of every run JSON.

    python3 compare_runs.py                 (from the test 10 folder; standard library only)
    python3 compare_runs.py --setup 1       (one setup only)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUPS = {1: HERE / "1.classic_episode_setup" / "runs", 2: HERE / "2.extended_episode_setup" / "runs"}


def label(run: dict) -> str:
    policy = run["policy"]
    if policy == "openjev_net":
        return f"openjev_net ({Path(run['network_run']).name})"
    if run.get("yaw_option") == "geometric":
        return f"{policy} + geometric yaw"
    if policy == "openjev" and run.get("network_run"):
        return f"openjev (network in shadow mode, {Path(run['network_run']).name})"
    return policy


def rows_of(setup: int) -> list[str]:
    out = []
    for p in sorted(SETUPS[setup].glob("*/*.json")):
        run = json.loads(p.read_text())
        s = run["summary"]
        net = s.get("network") or {}
        outcome = "finished" if s.get("task_finished") else s.get("stop_reason")
        if setup == 1:
            dist = f"{s['final_cube_to_target_cm']}"
        else:
            dist = f"{s['final_cube_1_to_target_cm']} / {s['final_cube_2_to_stack_cm']}" + ("" if s.get("cube_2_stacked") else " (not stacked)")
        agree = s.get("next_action_agrees_with_rules", {})
        agree_txt = f"{agree.get('right', '-')} / {agree.get('n', '-')}" if run["policy"] != "rules" else "-"
        conf = net.get("flag_confusion")
        conf_txt = f"tp {conf['tp']} fp {conf['fp']} fn {conf['fn']} tn {conf['tn']}" if conf else "-"
        esc = net.get("escalations", "-") if "escalations" in net else "-"
        out.append(f"| {p.parent.name.split('_')[0]} | {label(run)} | {outcome} | {s['steps']} | {net.get('grasp_attempts', '-')} | "
                   f"{net.get('yaw_offset_at_first_close_deg', '-')} | {dist} | {agree_txt} | {esc} | {conf_txt} |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=int, choices=[1, 2], default=None)
    args = parser.parse_args()
    for setup in ([args.setup] if args.setup else [1, 2]):
        title = "Setup 1: one cube, episode 99" if setup == 1 else "Setup 2: two cubes, episodes 99 and 100"
        dist = "Final cube to target, cm" if setup == 1 else "Final cube 1 to target / cube 2 to stack, cm"
        print(f"\n### {title}\n")
        print(f"| Run | Policy | Outcome | Steps | Grasp attempts | Yaw at first close, deg | {dist} | Next action right (router) | Escalations | Flag confusion (router wrong per rules vs escalated) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        print("\n".join(rows_of(setup)))


if __name__ == "__main__":
    main()
