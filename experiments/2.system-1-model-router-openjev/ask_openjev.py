#!/usr/bin/env python3
"""Ask OpenJev-4B (4-bit) one question about a state, with a closed set of allowed options.

Prints the selected option and its probability (plus the full distribution), for example:

    .venv/bin/python ask_openjev.py \\
        --state "The gripper is 10 cm above the cube." \\
        --question "How far is the cube from the gripper?" \\
        --options near far

Options can carry a description with "name=description":

    --options "near=closer than 11 cm" "far=farther than 11 cm"

Question types (same as the OpenJev / Laya request format):

- choice (default): pick one option, probabilities over the options.
- noul: yes/no; no options needed, the probability of "yes" is returned.
- score: options are ordered rubric levels (worst to best); returns the probability of each
         level and the expected level index.

The module is also importable: ``load_engine()`` once, then ``ask(engine, state, question, options)``
per question, which returns a small dict (selected option, its probability, all probabilities,
confidence, model time in seconds).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import openjev_4bit as q


def load_engine(model: str = q.HF_REPO_ID, device: str = "cuda:0", execution_mode: str = "expanded"):
    """Patch the upstream loader for 4-bit, then build OpenJev's DecisionEngine. Returns (engine, load_seconds)."""
    q.patch_openjev(device=device)
    from openjev.runtime.engine import DecisionEngine

    t0 = time.perf_counter()
    engine = DecisionEngine(str(q.artifact_dir(model)), device=device, execution_mode=execution_mode)
    return engine, time.perf_counter() - t0


def parse_options(items: list[str] | None) -> dict[str, str | None] | None:
    """["near", "far=farther than 11 cm"] -> {"near": None, "far": "farther than 11 cm"}."""
    if not items:
        return None
    options: dict[str, str | None] = {}
    for item in items:
        name, sep, description = item.partition("=")
        options[name.strip()] = description.strip() if sep else None
    return options


def build_question(question: str, options: dict[str, str | None] | None, qtype: str) -> dict:
    """One entry of the OpenJev ``questions`` block."""
    entry: dict = {"type": qtype, "instructions": question}
    if qtype == "choice":
        if not options:
            raise ValueError("choice questions need --options")
        entry["criteria"] = options
    elif qtype == "score":
        if not options:
            raise ValueError("score questions need --options (ordered rubric levels)")
        entry["criteria"] = [f"{name}: {desc}" if desc else name for name, desc in options.items()]
    elif qtype == "noul":
        if options:  # optional descriptions of the two outcomes, keys "false" / "true"
            entry["criteria"] = {k: v for k, v in options.items() if k in ("false", "true")}
    else:
        raise ValueError(f"unknown question type {qtype!r}")
    return entry


def ask(engine, state: str, question: str, options: dict[str, str | None] | None = None, qtype: str = "choice") -> dict:
    """Run one question through the engine and summarize the answer."""
    result = engine.predict({"state": state, "questions": {"q": build_question(question, options, qtype)}})
    answer = result["answers"]["q"]
    summary = {
        "type": qtype,
        "confidence": answer.get("confidence"),
        "model_seconds": result["runtime"]["seconds"],
        "input_tokens": result["usage"]["input_tokens"],
    }
    if qtype == "choice":
        summary["selected"] = answer["choice"]
        summary["probability"] = answer["probabilities"][answer["choice"]]
        summary["probabilities"] = answer["probabilities"]
    elif qtype == "noul":
        p_yes = answer["noul"]
        summary["selected"] = "yes" if p_yes >= 0.5 else "no"
        summary["probability"] = p_yes if p_yes >= 0.5 else 1 - p_yes
        summary["probabilities"] = {"yes": p_yes, "no": 1 - p_yes}
    else:  # score
        probs = answer["probabilities"]  # keys are level indices as strings
        names = list(options)
        by_name = {names[int(k)]: v for k, v in probs.items()}
        best = max(by_name, key=by_name.get)
        summary["selected"] = best
        summary["probability"] = by_name[best]
        summary["probabilities"] = by_name
        summary["expected_level_index"] = answer["score"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", required=True, help="free-text description of the situation")
    parser.add_argument("--question", required=True, help="the question asked about the state")
    parser.add_argument("--options", nargs="*", help='allowed options, "name" or "name=description"')
    parser.add_argument("--type", default="choice", choices=["choice", "noul", "score"], dest="qtype")
    parser.add_argument("--model", default=q.HF_REPO_ID, help="Hugging Face id (from the cache) or local artifact dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="expanded", choices=["expanded", "shared_prefix", "auto"])
    parser.add_argument("--json", action="store_true", help="print the summary as JSON only")
    args = parser.parse_args()

    options = parse_options(args.options)
    try:
        build_question(args.question, options, args.qtype)  # validate before the slow load
    except ValueError as exc:
        sys.exit(f"error: {exc}")

    engine, load_s = load_engine(args.model, args.device, args.execution_mode)
    t0 = time.perf_counter()
    summary = ask(engine, args.state, args.question, options, args.qtype)
    summary["end_to_end_seconds"] = time.perf_counter() - t0
    summary["engine_load_seconds"] = load_s

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    print(f"state    : {args.state}")
    print(f"question : {args.question}  [{args.qtype}]")
    print(f"selected : {summary['selected']}  (p = {summary['probability']:.4f})")
    print("probabilities:")
    for name, p in sorted(summary["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {p:7.4f}  {name}")
    print(f"confidence {summary['confidence']:.4f}, model time {1000 * summary['model_seconds']:.0f} ms "
          f"(includes warm-up if first call), engine load {load_s:.1f} s, {summary['input_tokens']} input tokens")


if __name__ == "__main__":
    main()
