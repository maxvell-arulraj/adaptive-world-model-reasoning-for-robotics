"""Label audit of round 3: representative sequences with their labels, reasons and evidence, as a markdown report.

Reads the rollouts of a runs folder (or the pilot), labels them with ``labels_v3.py`` under the given parameters and
writes ``audits/label_audit_<name>.md`` with:

* the counts of outcome labels and reasons per split, the rule-vs-outcome disagreement table;
* one sequence per situation of the audit list, chosen automatically where the data holds one: a failed grasp followed
  by a successful retry, several retries then stable completion, repeated failed grasps ending in a stall, a dropped
  cube followed by recovery, a near-target oscillation, short valid movements that stay acceptable, rule disagreement
  with acceptable observed progress, rule agreement with poor observed progress;
* for each sequence a per-step table: stage, finger state, the observations that matter, the router's proposal, the
  executed action and its source, the rule flag, the outcome label with its reason and evidence horizon.

A sensitivity sweep over the horizon (``--horizons``) reports how the label counts move, to choose the horizon on the
training-pool pilot rather than on test performance.

    .venv/bin/python 4.training-round-3/audit_labels.py --runs-dir 4.training-round-3/pilot/runs --name pilot
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels_v3 as lv  # noqa: E402

SITUATIONS = [
    ("failed_grasp_then_retry", "Failed grasp followed by a successful retry"),
    ("retries_then_stable", "Several retries followed by stable completion"),
    ("repeated_failed_stall", "Repeated failed grasps ending in a stall or at the step cap"),
    ("drop_then_recovery", "Dropped cube followed by recovery"),
    ("near_target_oscillation", "Near-target oscillation"),
    ("short_valid_moves", "Short valid movements that stay acceptable"),
    ("rule_wrong_progress_ok", "Rule disagreement with acceptable observed progress"),
    ("rule_ok_progress_poor", "Rule agreement with poor observed progress"),
]


def load_runs(runs_dirs: list[Path], splits: list[str] | None) -> list[dict]:
    runs = []
    for d in runs_dirs:
        for p in sorted(d.glob("*/*/*.json")):
            if p.name.endswith("_replay.json"):
                continue
            run = json.loads(p.read_text())
            if splits and run["spec"]["split"] not in splits:
                continue
            runs.append(run)
    return runs


def short(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def step_table(run: dict, decisions: list[lv.Decision], lo: int, hi: int) -> list[str]:
    by_index = {d.index: d for d in decisions}
    lines = ["| step | stage | fingers | cube xy / dz (cm) | target xy (cm) | gz (cm) | held | proposal (p) | executed by | action | rule | outcome | reason | evidence |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i in range(max(0, lo), min(len(run["states"]), hi + 1)):
        e = run["states"][i]
        if e.get("settle"):
            break
        m = lv.measures(e)
        r = e["router"]
        na = r.get("next_action")
        prop = f"{na['choice']} ({na['p']:.2f})" if na else "-"
        a = e.get("action")
        src = a["source"].split(" ")[0] if a else "-"
        act = str([round(v, 2) for v in a["values"]]) if a else "-"
        d = by_index.get(i)
        rule = "-" if d is None else ("FLAG" if d.rule["rule_flag"] else ("short" if d.rule["rule_short"] else "ok"))
        if d is None:
            out, reason, ev = "-", "-", "-"
        elif d.mask:
            out, reason, ev = "masked", d.reason, str(d.window_len)
        else:
            out, reason, ev = str(d.outcome), d.reason, f"{d.evidence_steps}/{d.window_len}"
        lines.append(f"| {e['step']} | {lv.STAGES[m['cube'] * 0 + lv.stage_of(m)]} (c{m['cube']}) | {r['fingers']} | {short(m['dxy_cube'])} / {short(m['dz_cube'])} | "
                     f"{short(m['dxy_target'])} | {short(m['gz'])} | {int(m['held'])} | {prop} | {src} | {act} | {rule} | {out} | {reason} | {ev} |")
    return lines


def find_situations(runs: list[dict], labelled: dict) -> dict[str, tuple[dict, int, int, str]]:
    """One (run, first step, last step, note) per situation, from the labelled rollouts."""
    found: dict[str, tuple] = {}
    for run in runs:
        decisions, meta = labelled[run["id"]]
        states = run["states"]
        ms = [lv.measures(e) for e in states]
        held = [m["held"] for m in ms]
        fingers = [e["router"]["fingers"] for e in states]
        stop = run["summary"]["stop_reason"]
        # grasp attempts: a close that ends without a hold, then one that holds
        attempts = []   # (start, end, success)
        i = 0
        while i < len(states):
            if fingers[i] == "closing" and (i == 0 or fingers[i - 1] not in ("closing", "holding")):
                j = i
                while j < len(states) and fingers[j] in ("closing", "holding", "closed_empty"):
                    j += 1
                success = any(held[i:j + 1]) and (j < len(states) and fingers[min(j, len(states) - 1)] != "opening" or any(held[i:min(j + 3, len(states))]))
                attempts.append((i, j, bool(any(held[i:min(j + 2, len(states))]))))
                i = j + 1
            else:
                i += 1
        src = [lv.source_kind(e) for e in states]
        failed = [a for a in attempts if not a[2]]
        ok = [a for a in attempts if a[2]]
        if "failed_grasp_then_retry" not in found and failed and ok and ok[-1][0] > failed[0][0] and meta["stable_success"]:
            if any(src[k] == "router" for k in range(failed[0][0], ok[-1][0])):
                found["failed_grasp_then_retry"] = (run, max(0, failed[0][0] - 3), ok[-1][1] + 2, f"{len(failed)} failed close(s), success at step {states[ok[-1][0]]['step']}")
        if "retries_then_stable" not in found and len(failed) >= 2 and ok and meta["outcome_class"] == "completed_stable":
            found["retries_then_stable"] = (run, max(0, failed[0][0] - 2), ok[-1][1] + 2, f"{len(failed)} failed closes before the stable completion")
        if "repeated_failed_stall" not in found and len(failed) >= 3 and stop in ("stalled", "step_cap") and run["driver"] == "router":
            found["repeated_failed_stall"] = (run, max(0, failed[0][0] - 2), min(len(states) - 1, failed[-1][1] + 6), f"{len(failed)} failed closes, stop {stop}")
        drops = [k for k in range(1, len(states)) if held[k - 1] and not held[k] and not ms[k - 1]["at_target"]]
        if "drop_then_recovery" not in found and drops and any(held[k] for k in range(drops[0] + 1, len(states))) and any(src[k] == "router" for k in range(drops[0], min(len(states), drops[0] + 20))):
            re = next(k for k in range(drops[0] + 1, len(states)) if held[k])
            found["drop_then_recovery"] = (run, max(0, drops[0] - 3), min(len(states) - 1, re + 3), f"hold lost at step {states[drops[0]]['step']}, held again at step {states[re]['step']}")
        # near-target oscillation: stage 5 with gz going up and down several times
        gz = [m["gz"] for m in ms]
        flips = 0
        first_flip = None
        for k in range(2, len(states)):
            if lv.stage_of(ms[k]) in (4, 5) and held[k] and (gz[k] - gz[k - 1]) * (gz[k - 1] - gz[k - 2]) < -1e-6 and abs(gz[k] - gz[k - 1]) > 0.004:
                flips += 1
                first_flip = first_flip or k
        if "near_target_oscillation" not in found and flips >= 4 and first_flip is not None:
            found["near_target_oscillation"] = (run, max(0, first_flip - 3), min(len(states) - 1, first_flip + 18), f"{flips} vertical direction changes while holding near the target")
        # short valid moves acceptable
        shorts = [d for d in decisions if d.rule["rule_short"] and not d.rule["rule_flag"] and d.mask == 0 and d.outcome == 0]
        if "short_valid_moves" not in found and len(shorts) >= 3:
            found["short_valid_moves"] = (run, max(0, shorts[0].index - 1), shorts[min(2, len(shorts) - 1)].index + 3, f"{len(shorts)} short-step rows labelled acceptable")
        dis = [d for d in decisions if d.rule["rule_flag"] and d.mask == 0 and d.outcome == 0 and d.executed_by == "router"]
        if "rule_wrong_progress_ok" not in found and dis:
            found["rule_wrong_progress_ok"] = (run, max(0, dis[0].index - 2), dis[0].index + dis[0].evidence_steps + 1, f"rule flag at step {dis[0].step}, progress within {dis[0].evidence_steps} steps")
        poor = [d for d in decisions if not d.rule["rule_flag"] and d.mask == 0 and d.outcome == 1 and d.executed_by == "router"]
        if "rule_ok_progress_poor" not in found and poor:
            found["rule_ok_progress_poor"] = (run, max(0, poor[0].index - 2), poor[0].index + poor[0].window_len + 1, f"rules agree at step {poor[0].step}, no progress in {poor[0].window_len} steps")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, nargs="+", default=[HERE / "runs"])
    parser.add_argument("--name", default="v3")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="splits to audit (the test and final splits stay out of the label design)")
    parser.add_argument("--horizon", type=int, default=lv.Params.horizon)
    parser.add_argument("--min-terminal", type=int, default=lv.Params.min_terminal)
    parser.add_argument("--progress-reference", default=lv.Params.progress_reference, choices=["record", "decision"])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 12, 16, 20, 24], help="sensitivity sweep")
    parser.add_argument("--out-dir", type=Path, default=HERE / "audits")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs_dir, args.splits)
    params = lv.Params(horizon=args.horizon, min_terminal=args.min_terminal, progress_reference=args.progress_reference)
    labelled = {run["id"]: lv.label_rollout(run, params) for run in runs}

    lines = [f"# Label audit {args.name} (spec {lv.LABEL_SPEC_VERSION})", "",
             f"Generated {datetime.datetime.now().isoformat(timespec='seconds')} from {len(runs)} rollouts of {[str(d) for d in args.runs_dir]}, splits {args.splits}. "
             f"Parameters: {json.dumps(params.record())}.", "",
             "Labels: `outcome` 1 = the evidence after the decision, under router continuation, shows persistent ineffective behaviour or a "
             "defined failure (intervention proxy); 0 = acceptable progress, recovery or stable completion; masked = no trustworthy evidence "
             "(window cut by an injection, by a rules-driven step, or too short at the end). `rule` = the rule-disagreement flag of rounds 1 and 2.", ""]

    # counts per split
    lines += ["## Counts", "", "| Split | Rollouts | Outcome classes | Decisions | Router-executed | Positive | Negative | Masked | Rule flags |", "|---|---|---|---|---|---|---|---|---|"]
    by_split: dict[str, list] = defaultdict(list)
    for run in runs:
        by_split[run["spec"]["split"]].append(run)
    reasons_all: Counter = Counter()
    for split, rs in by_split.items():
        decs = [d for r in rs for d in labelled[r["id"]][0]]
        classes = Counter(labelled[r["id"]][1]["outcome_class"] for r in rs)
        reasons_all.update(d.reason.split(":")[0] for d in decs)
        lines.append(f"| {split} | {len(rs)} | {dict(classes)} | {len(decs)} | {sum(d.executed_by == 'router' for d in decs)} | {sum(d.outcome == 1 for d in decs)} | "
                     f"{sum(d.outcome == 0 for d in decs)} | {sum(d.mask for d in decs)} | {sum(d.rule['rule_flag'] for d in decs)} |")
    lines += ["", "Reasons over all decisions: " + ", ".join(f"{k} {v}" for k, v in reasons_all.most_common()), ""]

    # rule vs outcome
    decs_all = [d for r in runs for d in labelled[r["id"]][0] if d.mask == 0 and d.executed_by == "router"]
    tab = Counter((d.rule["rule_flag"], d.outcome) for d in decs_all)
    lines += ["## Rule disagreement against the outcome target (usable, router-executed decisions)", "",
              "| | outcome 0 | outcome 1 |", "|---|---|---|",
              f"| rules agree (flag 0) | {tab[(0, 0)]} | {tab[(0, 1)]} |", f"| rules disagree (flag 1) | {tab[(1, 0)]} | {tab[(1, 1)]} |", "",
              f"Rows: {len(decs_all)}. Rule flags that the outcome target does not confirm: {tab[(1, 0)]}; outcome positives the rules miss: {tab[(0, 1)]}.", ""]
    by_stage = defaultdict(Counter)
    for d in decs_all:
        by_stage[d.stage][d.outcome] += 1
    lines += ["| Stage | Negative | Positive | Positive rate |", "|---|---|---|---|"]
    for s in sorted(by_stage):
        c = by_stage[s]
        lines.append(f"| {s} {lv.STAGES[s]} | {c[0]} | {c[1]} | {c[1] / (c[0] + c[1]):.2f} |")

    # horizon sensitivity
    lines += ["", "## Horizon sensitivity (same rollouts)", "", "| Horizon | Positive | Negative | Masked | Positive rate (usable) | no_progress_horizon | sub_progress | stage_advance |", "|---|---|---|---|---|---|---|---|"]
    for h in args.horizons:
        ph = lv.Params(horizon=h, min_terminal=min(args.min_terminal, h), progress_reference=args.progress_reference)
        ds = [d for r in runs for d in lv.label_rollout(r, ph)[0]]
        pos, neg, msk = sum(d.outcome == 1 for d in ds), sum(d.outcome == 0 for d in ds), sum(d.mask for d in ds)
        rc = Counter(d.reason.split(":")[0] for d in ds)
        lines.append(f"| {h} | {pos} | {neg} | {msk} | {pos / max(1, pos + neg):.3f} | {rc['no_progress_horizon']} | {rc['sub_progress']} | {rc['stage_advance']} |")

    # situations
    lines += ["", "## Representative sequences", ""]
    found = find_situations(runs, labelled)
    for key, title in SITUATIONS:
        lines += [f"### {title}", ""]
        if key not in found:
            lines += ["No example of this situation in the audited rollouts.", ""]
            continue
        run, lo, hi, note = found[key]
        decisions, meta = labelled[run["id"]]
        lines += [f"Rollout `{run['id']}` ({run['scene']}, episodes {run['episodes']}, driver {run['driver']}, plan {run['spec'].get('plan_name')}/{run['spec'].get('severity')}, "
                  f"outcome class {meta['outcome_class']}); {note}. Steps {run['states'][lo]['step']} to {run['states'][min(hi, len(run['states']) - 1)]['step']}.", ""]
        lines += step_table(run, decisions, lo, hi) + [""]

    # per-rollout table
    lines += ["## Rollouts", "", "| Rollout | Scene | Episodes | Driver | Plan | Outcome class | Injections (recovered) | Grasp attempts | Hold losses | Decisions | Pos | Neg | Masked | Longest positive run |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        decisions, meta = labelled[run["id"]]
        inj = ", ".join(f"{x['name']}@{x['step']}{'+' if x['recovered'] else '-'}" for x in meta["injections"]) or "-"
        lines.append(f"| {run['id']} | {run['scene']} | {run['episodes']} | {run['driver']} | {run['spec'].get('plan_name')}/{run['spec'].get('severity')} | {meta['outcome_class']} | {inj} | "
                     f"{meta['grasp_attempts']} | {meta['hold_losses']} | {meta['n_decisions']} | {meta['n_positive']} | {meta['n_negative']} | {meta['n_masked']} | {meta['longest_no_progress_router_run']} |")
    path = args.out_dir / f"label_audit_{args.name}.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"\n... wrote {path}")


if __name__ == "__main__":
    main()
