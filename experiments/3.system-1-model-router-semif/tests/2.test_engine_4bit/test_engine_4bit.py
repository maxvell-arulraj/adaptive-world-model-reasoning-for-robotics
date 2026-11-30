#!/usr/bin/env python3
"""SemIf's scorers through the 4-bit patch, then the fixed-prefix scorer of this experiment against them.

Part 1 answers the upstream example rows (``original-semif/examples/decisions.jsonl``) with SemIf's own paths: direct,
serial (exact-state cache) and shared (exact-state cache, one batch of questions).

Part 2 checks ``goal_prefix.FixedPrefixScorer`` on a state made of a fixed goal and a changing situation:

- with the ``evidence_first`` layout the prompt must be SemIf's prompt, token for token (same SHA-256);
- a cached answer must match the direct answer of the same prompt, up to the numerical noise of the split forward;
- answering another situation must leave the cache intact, so asking the first one again gives the same answer;
- the batched path must match the single path;
- with the ``situation_last`` layout the prompt changes, so only the time and the difference are reported.

Everything is printed and written to ``test_engine_4bit_<timestamp>.log`` next to this file.

    .venv/bin/python tests/2.test_engine_4bit/test_engine_4bit.py [--model Qwen/Qwen3.5-4B | /path/to/folder]
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch

# semif_4bit.py, ask_semif.py, goal_prefix.py and the original-semif/ clone are in the experiment folder, two levels above this file
EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENT_DIR))
import ask_semif
import goal_prefix
import semif_4bit as q

HERE = Path(__file__).resolve().parent
EXAMPLES = EXPERIMENT_DIR / "original-semif" / "examples" / "decisions.jsonl"
GOAL = "Goal: Pick up the cube with the gripper and place it on the target.\n\nCurrent situation: "
SITUATIONS = ["The gripper is open and holds nothing. To reach the cube, the gripper must move 19 cm in the +Y direction.",
              "The gripper is closed on the cube and holds it. To bring the cube to the target, the gripper must move 7 cm in the -X direction."]
QUESTIONS = {"next": ("What should the robot do next?", {"move toward the cube": "move the empty gripper toward the cube",
                                                         "move toward the target": "move the gripper, holding the cube, toward the target",
                                                         "release the cube": "open the fingers to put the cube down"}),
             "holding": ("Does the gripper hold the cube?", {"yes": "it holds the cube", "no": "it holds nothing"})}


def probabilities_gap(a: dict, b: dict) -> float:
    return max(abs(x - y) for x, y in zip(a["probabilities"], b["probabilities"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=q.HF_REPO_ID)
    parser.add_argument("--revision", default=q.REVISION)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = HERE / f"test_engine_4bit_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    from semif_phase1.direct import score
    from semif_phase1.serial import SerialPrefixScorer
    from semif_phase1.shared import score_shared

    log(f"SemIf scorers 4-bit test, {datetime.datetime.now().isoformat(timespec='seconds')}")
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, metadata, load_s = q.load_model(args.model, args.revision, args.device)
    log(f"load time: {load_s:.1f} s, kernels {metadata['kernels']}")
    log(f"GPU memory after load: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log()

    # 1. upstream paths on the upstream examples
    rows = [json.loads(line) for line in EXAMPLES.read_text().splitlines() if line.strip()]
    for row in rows:
        log(f"row {row['id']}: {row['question']}")
        for label in ["warm-up (1st direct)", "2nd direct", "3rd direct"]:
            t0 = time.perf_counter()
            result = score(model, tokenizer, row, metadata)
            log(f"  {label}: {1000 * (time.perf_counter() - t0):.1f} ms, {result['input_tokens']} tokens, "
                f"{dict(zip(result['option_ids'], [round(p, 3) for p in result['probabilities']]))}")
    log()
    serial = SerialPrefixScorer(model, tokenizer, metadata)
    for label in ["serial, cache miss", "serial, cache hit", "serial, cache hit"]:
        result = serial.score(rows[0])
        log(f"{label}: {1000 * result['total_seconds']:.1f} ms total, prefill {1000 * result['prefill_seconds']:.1f} ms, "
            f"copy {1000 * result['copy_seconds']:.1f} ms, suffix {1000 * result['suffix_forward_seconds']:.1f} ms, "
            f"{result['prefix_tokens']} of {result['input_tokens']} tokens cached")
    same_state = [{**row, "id": f"s{i}", "state": rows[0]["state"]} for i, row in enumerate(rows)]
    results, timing = score_shared(model, tokenizer, same_state, metadata)
    log(f"shared, {len(same_state)} questions on one state: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in timing.items()})}")
    log()

    # 2. fixed-prefix scorer
    def row_of(situation, key="next", row_id="r"):
        question, options = QUESTIONS[key]
        return ask_semif.build_row(GOAL + situation, question, options, "choice", row_id)

    scorer = goal_prefix.FixedPrefixScorer(model, tokenizer, metadata, "evidence_first")
    prefill = scorer.prefill(row_of(SITUATIONS[0]), GOAL)
    log(f"evidence_first prefill: {prefill['prefix_tokens']} tokens in {1000 * prefill['prefill_seconds']:.1f} ms")
    first = {}
    for i, situation in enumerate(SITUATIONS):
        reference = score(model, tokenizer, row_of(situation), metadata)
        cached = scorer.score(row_of(situation), GOAL)
        first[i] = cached
        log(f"situation {i + 1}: direct {1000 * reference['total_seconds']:.1f} ms, cached {1000 * cached['total_seconds']:.1f} ms "
            f"(copy {1000 * cached['copy_seconds']:.1f}, suffix {1000 * cached['suffix_forward_seconds']:.1f}), "
            f"{cached['computed_tokens']} of {cached['input_tokens']} tokens computed")
        log(f"  same prompt as SemIf: {cached['prompt_sha256'] == reference['prompt_sha256']}; "
            f"largest probability gap with direct: {probabilities_gap(cached, reference):.5f}; "
            f"same argmax: {cached['probabilities'].index(max(cached['probabilities'])) == reference['probabilities'].index(max(reference['probabilities']))}")
    again = scorer.score(row_of(SITUATIONS[0]), GOAL)
    log(f"situation 1 again after situation 2: largest probability gap {probabilities_gap(again, first[0]):.7f} (cache intact if 0)")
    batch, timing = scorer.score_batch([row_of(SITUATIONS[0], key, key) for key in QUESTIONS], GOAL)
    log(f"batch of {len(batch)} questions: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in timing.items()})}")
    log(f"  largest probability gap of the batch with the single path: {probabilities_gap(batch[0], first[0]):.5f}")
    log()

    late = goal_prefix.FixedPrefixScorer(model, tokenizer, metadata, "situation_last")
    prefill = late.prefill(row_of(SITUATIONS[0]), GOAL)
    log(f"situation_last prefill: {prefill['prefix_tokens']} tokens in {1000 * prefill['prefill_seconds']:.1f} ms")
    for i, situation in enumerate(SITUATIONS):
        cached = late.score(row_of(situation), GOAL)
        log(f"situation {i + 1}: cached {1000 * cached['total_seconds']:.1f} ms (copy {1000 * cached['copy_seconds']:.1f}, "
            f"suffix {1000 * cached['suffix_forward_seconds']:.1f}), {cached['computed_tokens']} of {cached['input_tokens']} tokens computed; "
            f"largest probability gap with evidence_first: {probabilities_gap(cached, first[i]):.5f}")
    log()
    log(f"GPU memory at the end: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log()
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
