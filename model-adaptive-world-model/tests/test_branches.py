#!/usr/bin/env python3
"""Focused test of the two branches of the adaptive reasoning system's loop, without the language model.

``loop.ScriptedRouter`` (the rule policy answering as the router, probability 1) drives ``loop.run_episode`` on one
single-cube scene, with the real gate (round 9 network) and the real world-model branch (LeWM + CEM). The threshold is
forced so that each branch is exercised on purpose:

A. **System 1 branch** (``threshold`` above 1, mode ``adaptive``): no proposal can be rejected; every step must be
   executed by System 1 with the action ``scene.action`` builds from the proposal, the world model is never called.
B. **World-model branch** (``threshold`` 0, scope ``all``, mode ``adaptive``): every judged proposal is rejected; every
   plan must commit ``exec_steps`` actions that are executed without asking the router, every executed action must be
   the clipped plan action, inside [-1, 1], and the plan records (goal, cost, time) must be complete.
C. **Shadow mode** (mode ``shadow``, threshold 0): the gate rejects on paper at every step but System 1 executes;
   the trajectory must equal the one of ``router_only`` step for step (the gate never changes an action in shadow).
D. **Bounded hand-over** (threshold 0, scope ``all``, ``max_plans_in_row`` 2, ``cooldown_steps`` 3): two plans in a
   row, then the next rejection is overridden and System 1 executes for the cooldown, then the world model plans
   again; the pattern of branches must follow exactly from the two numbers.
E. **Box-constrained CEM** (``action_box=True``, threshold 0, scope ``all``): no planned action value outside
   [-1, 1], so the executed actions are the planned ones (no value clipped).
F. In every run, the gate summaries recorded on line equal the causal summaries ``labels_v3.label_rollout`` computes
   afterwards from the stored rollout, and ``decisions.jsonl`` holds one record per executed step with the router
   choice, the gate score, the branch and the final action.

Runs in the test 9 venv (GPU for LeWM; about 2 GB of RAM):

    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python tests/test_branches.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from adaptive_wm import loop  # noqa: E402
from adaptive_wm.gate import SUMMARY_COLUMNS, ConfidenceGate  # noqa: E402
from adaptive_wm.planner import WorldModelBranch  # noqa: E402
from adaptive_wm.world_model import LeWorldModel  # noqa: E402

lv, rl = loop.lv, loop.rl


def spec_of(name: str, episode: int, max_steps: int) -> dict:
    return {"id": name, "split": "test", "kind": "single", "episodes": [episode], "driver": "router", "plan": [], "plan_name": "control",
            "severity": "moderate", "seed": 0, "max_steps": max_steps}


def check_summaries(out: dict) -> tuple[bool, int]:
    decisions, _ = lv.label_rollout(out)
    by_index = {d.index: d for d in decisions}
    n, ok = 0, True
    for i, s in enumerate(out["states"]):
        g = s.get("gate")
        if g is None or i not in by_index:
            continue
        n += 1
        ok &= all(g["summaries"][c] == by_index[i].causal[c] for c in SUMMARY_COLUMNS)
    return ok, n


def check_decisions(run_dir: Path, out: dict) -> bool:
    recs = [json.loads(x) for x in (run_dir / "decisions.jsonl").read_text().splitlines()]
    executed = [s for s in out["states"] if "action" in s and not s.get("settle")]
    if len(recs) != len(executed):
        return False
    need = {"step", "router", "gate", "branch", "action", "source"}
    return all(need <= set(r) for r in recs) and all(r["action"] == [round(float(v), 4) for v in s["action"]["values"]] for r, s in zip(recs, executed))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=int, default=101)
    parser.add_argument("--steps-a", type=int, default=250)
    parser.add_argument("--steps-b", type=int, default=30)
    args = parser.parse_args()
    t0 = time.perf_counter()
    out_root = HERE / "results" / "branches"          # run folders, overwritten by the next run of the test
    out_root.mkdir(parents=True, exist_ok=True)
    router = loop.ScriptedRouter()
    wm = LeWorldModel(device="cuda")
    results, ok_all = {}, True

    # A. System 1 branch
    gate = ConfidenceGate(threshold=1.01, scope="grasp")
    branch = WorldModelBranch(wm)
    out = loop.run_episode(spec_of("A_system1", args.episode, args.steps_a), router, out_root, gate=gate, branch=branch, mode="adaptive", quiet=True)
    s = out["summary"]
    executed = [e for e in out["states"] if "action" in e and not e.get("settle")]
    ok = s["branches"]["world_model"] == 0 and branch.n_plans == 0 and all(e["branch"] == "system1" and e["action"]["source"] == "router" for e in executed)
    sm_ok, n_sm = check_summaries(out)
    dec_ok = check_decisions(out_root / "A_system1", out)
    results["A"] = {"ok": bool(ok and sm_ok and dec_ok), "steps": s["steps"], "stop": s["stop_reason"], "stable_success": s["stable_success"],
                    "branches": s["branches"], "summaries_checked": n_sm, "summaries_equal": sm_ok, "decisions_log": dec_ok,
                    "gate_score_max": s["gate"]["score_max"], "gate_in_scope_steps": s["gate"]["in_scope_steps"], "gate_above_threshold_at_calibrated": None}
    print(f"A. System 1 branch: {s['steps']} steps, stop {s['stop_reason']}, stable success {s['stable_success']}, branches {s['branches']}, "
          f"summaries {n_sm} equal {sm_ok}, decisions log {dec_ok} -> {'ok' if results['A']['ok'] else 'BAD'}")
    ok_all &= results["A"]["ok"]

    # B. World-model branch
    gate = ConfidenceGate(threshold=0.0, scope="all")
    branch = WorldModelBranch(wm)
    out = loop.run_episode(spec_of("B_world_model", args.episode, args.steps_b), router, out_root, gate=gate, branch=branch, mode="adaptive", quiet=True)
    s = out["summary"]
    executed = [e for e in out["states"] if "action" in e and not e.get("settle")]
    plans = out["world_model_plans"]
    asked = [e for e in executed if e.get("labels") is not None]
    good_actions = all(e["branch"] == "world_model" and all(-1.0 <= v <= 1.0 for v in e["action"]["values"]) for e in executed)
    plan_steps = [e["step"] for e in executed if not e["world_model"]["committed"]]
    committed_ok = all(e["world_model"]["committed"] == (e["step"] not in plan_steps) for e in executed)
    match_plan = all(e["action"]["values"] == plans[e["world_model"]["plan_id"] - 1]["executed"][e["world_model"]["index_in_plan"]] for e in executed)
    every_5 = all(b - a == branch.exec_steps for a, b in zip(plan_steps, plan_steps[1:]))
    rec_ok = all(all(k in p for k in ("goal_index", "elite_cost", "start_goal_distance", "plan_seconds", "after_block_goal_distance")) for p in plans[:-1])
    sm_ok, n_sm = check_summaries(out)
    dec_ok = check_decisions(out_root / "B_world_model", out)
    ok = len(plans) > 0 and good_actions and committed_ok and match_plan and every_5 and rec_ok and len(asked) == len(plans) and sm_ok and dec_ok
    results["B"] = {"ok": bool(ok), "steps": s["steps"], "plans": len(plans), "router_asked": len(asked), "plan_steps": plan_steps,
                    "actions_in_box": good_actions, "committed_flags": committed_ok, "actions_equal_plan": match_plan, "replan_every_exec_steps": every_5,
                    "plan_records_complete": rec_ok, "summaries_equal": sm_ok, "decisions_log": dec_ok, "world_model": s["world_model"],
                    "goal_indices": [p["goal_index"] for p in plans], "elite_costs": [round(p["elite_cost"], 2) for p in plans],
                    "start_goal_distances": [round(p["start_goal_distance"], 2) for p in plans],
                    "after_block_distances": [round(p.get("after_block_goal_distance", float("nan")), 2) for p in plans]}
    print(f"B. world-model branch: {s['steps']} steps, {len(plans)} plans at steps {plan_steps}, router asked {len(asked)} times, actions in box "
          f"{good_actions}, committed flags {committed_ok}, actions = plan {match_plan}, records {rec_ok}, summaries {sm_ok}, decisions log {dec_ok}; "
          f"{s['world_model']['plan_seconds_mean']} s per plan -> {'ok' if ok else 'BAD'}")
    print(f"   start->goal latent distance {results['B']['start_goal_distances']}, after the block {results['B']['after_block_distances']}")
    ok_all &= results["B"]["ok"]

    # C. shadow mode equals router_only
    gate = ConfidenceGate(threshold=0.0, scope="all")
    sh = loop.run_episode(spec_of("C_shadow", args.episode, args.steps_a), router, out_root, gate=gate, mode="shadow", quiet=True)
    ro = loop.run_episode(spec_of("C_router_only", args.episode, args.steps_a), router, out_root, mode="router_only", quiet=True)
    a_sh = [e["action"]["values"] for e in sh["states"] if "action" in e]
    a_ro = [e["action"]["values"] for e in ro["states"] if "action" in e]
    same = len(a_sh) == len(a_ro) and all(np.allclose(x, y) for x, y in zip(a_sh, a_ro))
    would = sh["summary"]["gate"]["would_reject_in_shadow"]
    ok = same and would > 0 and sh["summary"]["branches"]["world_model"] == 0
    results["C"] = {"ok": bool(ok), "steps_shadow": len(a_sh), "steps_router_only": len(a_ro), "identical": same, "would_reject": would}
    print(f"C. shadow vs router_only: {len(a_sh)} / {len(a_ro)} executed steps, identical {same}, shadow would have rejected {would} -> {'ok' if ok else 'BAD'}")
    ok_all &= results["C"]["ok"]

    # D. bounded hand-over
    gate = ConfidenceGate(threshold=0.0, scope="all")
    branch = WorldModelBranch(wm)
    out = loop.run_episode(spec_of("D_hand_over", args.episode, 40), router, out_root, gate=gate, branch=branch, mode="adaptive", quiet=True,
                           max_plans_in_row=2, cooldown_steps=3)
    executed = [e for e in out["states"] if "action" in e and not e.get("settle")]
    pattern = "".join("W" if e["branch"] == "world_model" else "S" for e in executed)
    expected = ("W" * 10 + "S" * 3) * 10
    expected = expected[: len(pattern)]
    overrides = [e["gate"].get("override") for e in executed if e.get("gate") and e["gate"].get("override")]
    sm_ok, n_sm = check_summaries(out)
    ok = pattern == expected and set(overrides) <= {"plan_limit", "cooldown"} and "plan_limit" in overrides and sm_ok
    results["D"] = {"ok": bool(ok), "pattern": pattern, "expected": expected, "overrides": overrides, "summaries_equal": sm_ok}
    print(f"D. bounded hand-over (2 plans, cooldown 3): branches {pattern} (W = world model, S = System 1), expected {expected}; "
          f"overrides {overrides} -> {'ok' if ok else 'BAD'}")
    ok_all &= results["D"]["ok"]

    # E. box-constrained CEM
    gate = ConfidenceGate(threshold=0.0, scope="all")
    branch = WorldModelBranch(wm, action_box=True)
    out = loop.run_episode(spec_of("E_action_box", args.episode, 20), router, out_root, gate=gate, branch=branch, mode="adaptive", quiet=True)
    plans = out["world_model_plans"]
    raw_max = max(abs(v) for p_ in plans for a in p_["executed_raw"] for v in a)
    clipped = sum(p_["clipped_values"] for p_ in plans)
    ok = len(plans) > 0 and clipped == 0 and raw_max <= 1.0 + 1e-4
    results["E"] = {"ok": bool(ok), "plans": len(plans), "largest_planned_value": raw_max, "clipped_values": clipped,
                    "start_goal_distances": [round(p_["start_goal_distance"], 2) for p_ in plans],
                    "after_block_distances": [round(p_.get("after_block_goal_distance", float("nan")), 2) for p_ in plans],
                    "elite_costs": [round(p_["elite_cost"], 2) for p_ in plans]}
    print(f"E. box-constrained CEM: {len(plans)} plans, largest planned |value| {raw_max:.4f}, clipped values {clipped}; elite costs "
          f"{results['E']['elite_costs']}, start->goal {results['E']['start_goal_distances']}, after the block {results['E']['after_block_distances']} "
          f"-> {'ok' if ok else 'BAD'}")
    ok_all &= results["E"]["ok"]

    results["seconds"] = time.perf_counter() - t0
    results["result"] = "PASS" if ok_all else "FAIL"
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "test_branches.json").write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"RESULT {results['result']} ({results['seconds']:.0f} s)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
