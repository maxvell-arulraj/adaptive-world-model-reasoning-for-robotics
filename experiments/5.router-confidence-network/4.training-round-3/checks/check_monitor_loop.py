"""Check the monitor hook of the loop without the router: a stub router proposes the rule decision with made-up
probabilities, a trained run (round 3 or 4) judges every proposal in shadow mode and then in apply mode, and the stored
rollouts are inspected: every judged step holds a judgement, the round 4 buffer length follows the step index, the apply
mode hands flagged steps to the rule stand-in and the yaw slot follows ``--yaw``. Runs in the test 9 venv (simulator).

    MUJOCO_GL=egl <test 9 venv>/bin/python 4.training-round-3/checks/check_monitor_loop.py --run <training run> [--episode 42]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R3 = HERE.parent
sys.path.insert(0, str(R3))
import rollout_loop as rl  # noqa: E402
import history_net as hn  # noqa: E402


class StubRouter:
    """Answers the rule decision with flat probabilities: exercises the monitor path, not the router."""

    model_id = "stub (rule decision, flat probabilities)"

    def decide(self, view: dict, scene) -> dict:
        d = rl.rules_decision(view)
        probs = {a: (0.6 if a == view["phase"] else 0.05) for a in rl.ee.ACTIONS}
        d["next_action"].update({"p": 0.6, "probabilities": probs, "seconds": 0.0, "tokens": 0})
        if d["move"] is not None:
            m = d["move"]
            answers = {}
            if m["axes"] == "Z":
                answers["step_Z"] = {"choice": f"{m['steps_cm']['Z']} cm", "probabilities": {"0.5 cm": 0.5, "2 cm": 0.5}}
            else:
                answers["axes"] = {"choice": m["axes"], "probabilities": {"X": 0.3, "Y": 0.3, "XY": 0.4}}
                for ax in "XY":
                    sign = m["signs"].get(ax, "+")
                    answers[f"sign_{ax}"] = {"choice": f"{sign}{ax}", "probabilities": {f"+{ax}": 0.5, f"-{ax}": 0.5}}
                    answers[f"step_{ax}"] = {"choice": f"{m['steps_cm'].get(ax, 2)} cm", "probabilities": {"0.5 cm": 0.5, "2 cm": 0.5}}
            d["movement_answers"] = answers
        return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None, help="force a threshold (a low value makes apply mode intervene)")
    parser.add_argument("--out-dir", type=Path, default=R3 / "pilot" / "monitor_check")
    args = parser.parse_args()
    rl.install_stage13()
    monitor = hn.load_predictor(args.run)
    if args.threshold is not None:
        monitor.threshold = args.threshold
    out_dir = args.out_dir / args.run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in ("shadow", "apply"):
        spec = {"id": f"check-{mode}", "split": "check", "kind": "single", "episodes": [args.episode], "driver": "router", "plan": [],
                "severity": "moderate", "seed": 0, "yaw": "network", "max_steps": 60}
        out = rl.run_rollout(spec, StubRouter(), out_dir, monitor=monitor, monitor_mode=mode, yaw="network", quiet=True)
        states = [s for s in out["states"] if s.get("labels") is not None]
        assert all("network" in s for s in states), "a judged step without a judgement"
        if isinstance(monitor, hn.HistoryPredictor):
            for s in states:
                assert s["network"]["history_len"] == min(monitor.history_len, s["step"]), (s["step"], s["network"]["history_len"])
        sources = {s["action"]["source"] for s in states}
        interventions = sum(s["network"]["intervene"] for s in states)
        if mode == "shadow":
            assert sources <= {"router"}, sources
        else:
            assert interventions == sum("stand-in" in s["action"]["source"] for s in states), (interventions, sources)
        yaw_steps = [s for s in states if s["action"]["applied_choice"] in rl.cn.YAW_ACTIONS and s["action"]["source"] == "router"]
        for s in yaw_steps:
            assert abs(s["action"]["values"][3] - round(s["network"]["yaw"], 4)) < 1e-6, (s["step"], s["action"]["values"][3], s["network"]["yaw"])
        results[mode] = {"steps": out["summary"]["steps"], "stop": out["summary"]["stop_reason"], "judged": len(states), "interventions": interventions,
                         "sources": sorted(sources), "stable_success": out["summary"]["stable_success"]}
    print(json.dumps({"run": str(args.run), "model": type(monitor).__name__, "threshold": monitor.threshold, **results}, indent=1))
    print("monitor loop check passed; outputs in", out_dir)


if __name__ == "__main__":
    main()
