#!/usr/bin/env python3
"""Ask SemIf (Qwen3.5-4B, 4-bit) one question about a state, with a closed set of allowed options.

Prints the selected option and its probability (plus the full distribution), for example:

    .venv/bin/python ask_semif.py \\
        --state "The gripper is 10 cm above the cube." \\
        --question "How far is the cube from the gripper?" \\
        --options near far

Options can carry a description with "name=description":

    --options "near=closer than 11 cm" "far=farther than 11 cm"

Question types, the same as ask_openjev.py. SemIf itself only has the categorical readout, so the other two are written
on top of it:

- choice (default): pick one option, probabilities over the options.
- noul: yes/no, a choice between "Yes" and "No"; no options needed, the probability of "yes" is returned.
- score: options are ordered rubric levels (worst to best), asked as a choice; returns the probability of each
         level and the expected level index.

The module is also importable with the interface of ask_openjev.py: ``load_engine()`` once, then
``ask(engine, state, question, options)`` per question, which returns a small dict (selected option, its probability,
all probabilities, confidence, model time in seconds). ``ask_many()`` answers several questions on one state with
SemIf's ``shared`` mode.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import semif_4bit as q


class Engine:
    """The loaded model and the scorer of the execution mode: ``direct`` or ``serial``."""

    def __init__(self, model, tokenizer, metadata: dict, execution_mode: str):
        from semif_phase1.serial import SerialPrefixScorer

        self.model, self.tokenizer, self.metadata = model, tokenizer, metadata
        self.execution_mode = execution_mode
        self.serial = SerialPrefixScorer(model, tokenizer, metadata) if execution_mode == "serial" else None


def load_engine(model: str = q.HF_REPO_ID, device: str = "cuda", execution_mode: str = "direct", revision: str = q.REVISION):
    """Patch the upstream loader for 4-bit, then load the model. Returns (engine, load_seconds)."""
    loaded, tokenizer, metadata, load_s = q.load_model(model, revision, device)
    return Engine(loaded, tokenizer, metadata, execution_mode), load_s


def parse_options(items: list[str] | None) -> dict[str, str | None] | None:
    """["near", "far=farther than 11 cm"] -> {"near": None, "far": "farther than 11 cm"}."""
    if not items:
        return None
    options: dict[str, str | None] = {}
    for item in items:
        name, sep, description = item.partition("=")
        options[name.strip()] = description.strip() if sep else None
    return options


def build_row(state: str, question: str, options: dict[str, str | None] | None, qtype: str = "choice", row_id: str = "q") -> dict:
    """One SemIf input row. SemIf shows the model only the description, so it also carries the name of the option."""
    if qtype == "noul":
        entries = [{"id": "yes", "description": "Yes"}, {"id": "no", "description": "No"}]
    elif qtype in ("choice", "score"):
        if not options:
            raise ValueError(f"{qtype} questions need --options")
        entries = [{"id": name, "description": f"{name}: {desc}" if desc else name} for name, desc in options.items()]
    else:
        raise ValueError(f"unknown question type {qtype!r}")
    return {"id": row_id, "state": state, "question": question, "options": entries}


def summarize(result: dict, qtype: str = "choice") -> dict:
    """The dict returned by ask_openjev.ask, from one SemIf result row."""
    probs = dict(zip(result["option_ids"], result["probabilities"]))
    best = max(probs, key=probs.get)
    entropy = -sum(p * math.log(p) for p in probs.values() if p > 0)
    summary = {
        "type": qtype,
        "selected": best,
        "probability": probs[best],
        "probabilities": probs,
        "confidence": 1 - entropy / math.log(len(probs)),  # 1 minus the normalized entropy
        "model_seconds": result.get("forward_seconds"),
        "input_tokens": result["input_tokens"],
    }
    if qtype == "score":
        summary["expected_level_index"] = sum(i * p for i, p in enumerate(probs.values()))
    return summary


def ask(engine: Engine, state: str, question: str, options: dict[str, str | None] | None = None, qtype: str = "choice") -> dict:
    """Run one question through the scorer of the engine and summarize the answer."""
    from semif_phase1.direct import score

    row = build_row(state, question, options, qtype)
    result = engine.serial.score(row) if engine.serial else score(engine.model, engine.tokenizer, row, engine.metadata)
    return summarize(result, qtype)


def ask_many(engine: Engine, state: str, questions: dict[str, tuple[str, dict[str, str | None]]]) -> tuple[dict, dict]:
    """Several choice questions on one state with SemIf's ``shared`` mode: the state once, then one batch of suffixes."""
    from semif_phase1.shared import score_shared

    rows = [build_row(state, question, options, "choice", name) for name, (question, options) in questions.items()]
    results, timing = score_shared(engine.model, engine.tokenizer, rows, engine.metadata)
    return {result["id"]: summarize(result) for result in results}, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", required=True, help="free-text description of the situation")
    parser.add_argument("--question", required=True, help="the question asked about the state")
    parser.add_argument("--options", nargs="*", help='allowed options, "name" or "name=description"')
    parser.add_argument("--type", default="choice", choices=["choice", "noul", "score"], dest="qtype")
    parser.add_argument("--model", default=q.HF_REPO_ID, help="Hugging Face id (from the cache) or local folder")
    parser.add_argument("--revision", default=q.REVISION, help="commit of the Hugging Face id")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-mode", default="direct", choices=["direct", "serial"])
    parser.add_argument("--json", action="store_true", help="print the summary as JSON only")
    args = parser.parse_args()

    options = parse_options(args.options)
    try:
        build_row(args.state, args.question, options, args.qtype)  # validate before the slow load
    except ValueError as exc:
        sys.exit(f"error: {exc}")

    engine, load_s = load_engine(args.model, args.device, args.execution_mode, args.revision)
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
