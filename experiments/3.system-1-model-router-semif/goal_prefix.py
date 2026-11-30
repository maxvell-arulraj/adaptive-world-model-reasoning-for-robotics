"""Prefix caches that live across requests: only what changes between two robot states is computed.

SemIf's own reuse paths (``serial``, ``shared``) hit their cache only when the whole state is exactly the same, so a
state made of a fixed goal and a changing situation is recomputed from its first token at every request. A router sends
the same goal, the same questions and the same options again and again, so this module caches the fixed beginning once
at start-up and copies that cache for each request.

Two prompt layouts:

- ``evidence_first`` : SemIf's prompt, unchanged (evidence, criterion, options). The cache stops inside the evidence,
                       so the changing situation, the question and the options are computed at each request. One cache
                       for each fixed state text.
- ``situation_last`` : the same fields with the evidence at the end (criterion, options, evidence). The cache also holds
                       the question and the options, so only the changing situation is computed. One cache for each
                       question. This changes the prompt, so the answers can differ from SemIf's layout.
"""

from __future__ import annotations

import copy
import json
import time

import torch
from semif_phase1.core import DIRECT_SYSTEM, LETTERS, digest, softmax, synchronize, validate_row
from semif_phase1.direct import _slot_ids
from semif_phase1.shared import _state_prefix, _suffix_layout

LAYOUTS = ("evidence_first", "situation_last")


def payload(row: dict, layout: str) -> str:
    """The user turn. ``evidence_first`` gives the exact text of ``semif_phase1.core.direct_messages``."""
    options = [{"letter": LETTERS[i], "description": o["description"]} for i, o in enumerate(row["options"])]
    if layout == "evidence_first":
        fields = {"evidence": row["state"], "criterion": row["question"], "options": options}
    else:
        fields = {"criterion": row["question"], "options": options, "evidence": row["state"]}
    return json.dumps(fields, ensure_ascii=False)


class FixedPrefixScorer:
    """Score decisions whose state starts with a known fixed text, from a cache of everything before the change."""

    def __init__(self, model, tokenizer, metadata: dict, layout: str = "evidence_first", max_tokens: int = 4096):
        if layout not in LAYOUTS:
            raise ValueError(f"unknown layout {layout!r}")
        self.model = model
        self.tokenizer = tokenizer
        self.metadata = {**metadata, "serving_config": f"fixed-prefix-{layout}-v1"}
        self.layout = layout
        self.max_tokens = max_tokens
        self.device = next(model.parameters()).device
        self.entries = {}  # cache key -> {"prefix": token ids, "cache": native cache}
        self.slots = {}    # option count -> answer-slot token ids

    def _prompt(self, row: dict) -> str:
        validate_row(row)
        turns = [{"role": "system", "content": DIRECT_SYSTEM}, {"role": "user", "content": payload(row, self.layout)}]
        return self.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _encode(self, row: dict) -> tuple[list[int], list[int], str]:
        prompt = self._prompt(row)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not ids or len(ids) > self.max_tokens:
            raise ValueError(f"Row {row['id']}: {len(ids)} input tokens exceed limit {self.max_tokens}; no truncation allowed")
        count = len(row["options"])
        if count not in self.slots:
            self.slots[count] = _slot_ids(self.tokenizer, count)
        return ids, self.slots[count], digest(prompt)

    def _key(self, row: dict, fixed_state: str) -> tuple:
        if self.layout == "evidence_first":
            return (fixed_state,)
        return (fixed_state, row["question"], tuple(o["description"] for o in row["options"]))

    def _forward(self, input_ids: list[int], total: int, cache=None):
        inputs = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.ones((1, total), dtype=torch.long, device=self.device),
        }
        if cache is not None:
            inputs["past_key_values"] = cache
        return self.model(**inputs, use_cache=True, return_dict=True, logits_to_keep=1)

    def prefill(self, row: dict, fixed_state: str) -> dict:
        """Compute and keep the cache of everything before the end of ``fixed_state``. Returns its size and time."""
        key = self._key(row, fixed_state)
        if key in self.entries:
            return {"prefix_tokens": len(self.entries[key]["prefix"]), "prefill_seconds": 0.0}
        if not row["state"].startswith(fixed_state):
            raise ValueError("The state does not start with the fixed text")
        prompt = self._prompt(row)
        body = json.dumps(fixed_state, ensure_ascii=False)[1:-1]  # the text as written inside the JSON payload
        if prompt.count(body) != 1:
            raise ValueError("Cannot locate the fixed text in the prompt")
        # Tokens at the boundary can merge with what follows, so the last one stays out of the cache.
        prefix = self.tokenizer.encode(prompt[: prompt.index(body) + len(body)], add_special_tokens=False)[:-1]
        self.model.eval()
        with torch.inference_mode():
            synchronize(self.device)
            mark = time.perf_counter()
            output = self._forward(prefix, len(prefix))
            cache = output.past_key_values
            del output
            synchronize(self.device)
            seconds = time.perf_counter() - mark
        if cache is None or cache.get_seq_length() != len(prefix):
            raise RuntimeError("Invalid native prefix cache")
        self.entries[key] = {"prefix": prefix, "cache": cache}
        return {"prefix_tokens": len(prefix), "prefill_seconds": seconds}

    def _result(self, row, ids, slots, prompt_hash, vocabulary, prefix_tokens, computed_tokens) -> dict:
        selected = vocabulary[slots].cpu().tolist()
        return {
            "id": row["id"],
            "option_ids": [option["id"] for option in row["options"]],
            "probabilities": softmax(selected),
            "option_logits": selected,
            "input_tokens": len(ids),
            "prefix_tokens": prefix_tokens,
            "computed_tokens": computed_tokens,
            "prompt_sha256": prompt_hash,
            "model": self.metadata,
            "probability_status": "conditional option score; uncalibrated as decision confidence",
        }

    def score(self, row: dict, fixed_state: str) -> dict:
        """One decision: copy the cache, compute the rest of the prompt, read the option logits."""
        started = time.perf_counter()
        self.prefill(row, fixed_state)
        entry = self.entries[self._key(row, fixed_state)]
        ids, slots, prompt_hash = self._encode(row)
        prefix = entry["prefix"]
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("The fixed prefix does not match the full prompt")
        with torch.inference_mode():
            synchronize(self.device)
            mark = time.perf_counter()
            branch = copy.deepcopy(entry["cache"])
            synchronize(self.device)
            copy_seconds = time.perf_counter() - mark
            mark = time.perf_counter()
            output = self._forward(ids[len(prefix):], len(ids), branch)
            synchronize(self.device)
            suffix_seconds = time.perf_counter() - mark
            result = self._result(row, ids, slots, prompt_hash, output.logits[0, -1, :].float(), len(prefix), len(ids) - len(prefix))
            del output, branch
        return {**result, "copy_seconds": copy_seconds, "suffix_forward_seconds": suffix_seconds,
                "forward_seconds": suffix_seconds, "total_seconds": time.perf_counter() - started}

    def score_batch(self, rows: list[dict], fixed_state: str) -> tuple[list[dict], dict]:
        """Several questions on one state, ``evidence_first`` only: computes the rest of the state once, then the
        question suffixes in one batch, the same way as ``semif_phase1.shared.score_shared`` but from the fixed cache."""
        if self.layout != "evidence_first":
            raise ValueError("Batched suffixes need one common cache, which only evidence_first has")
        if not rows or any(row["state"] != rows[0]["state"] for row in rows[1:]):
            raise ValueError("Batched scoring requires one nonempty exact state")
        started = time.perf_counter()
        self.prefill(rows[0], fixed_state)
        fixed = self.entries[self._key(rows[0], fixed_state)]["prefix"]
        cache = self.entries[self._key(rows[0], fixed_state)]["cache"]
        encoded = [self._encode(row) for row in rows]
        state_ids = _state_prefix(self.tokenizer, rows[0]["state"])
        if state_ids[: len(fixed)] != fixed or len(state_ids) <= len(fixed):
            raise ValueError("The fixed prefix does not match the state prefix")
        if any(ids[: len(state_ids)] != state_ids or len(ids) <= len(state_ids) for ids, _, _ in encoded):
            raise ValueError("The state prefix does not match every full prompt")
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        layout, ends = _suffix_layout([ids[len(state_ids):] for ids, _, _ in encoded], len(state_ids), pad)
        positions = sorted(set(ends))
        with torch.inference_mode():
            synchronize(self.device)
            mark = time.perf_counter()
            branch = copy.deepcopy(cache)
            synchronize(self.device)
            copy_seconds = time.perf_counter() - mark
            mark = time.perf_counter()
            output = self._forward(state_ids[len(fixed):], len(state_ids), branch)
            del output
            synchronize(self.device)
            state_seconds = time.perf_counter() - mark
            mark = time.perf_counter()
            branch.reorder_cache(torch.zeros(len(rows), dtype=torch.long, device=self.device))
            inputs = {key: torch.tensor(value, dtype=torch.long, device=self.device) for key, value in layout.items()}
            output = self.model(**inputs, past_key_values=branch, use_cache=True, return_dict=True,
                                logits_to_keep=torch.tensor(positions, dtype=torch.long, device=self.device))
            synchronize(self.device)
            suffix_seconds = time.perf_counter() - mark
            computed = len(state_ids) - len(fixed) + sum(len(ids) - len(state_ids) for ids, _, _ in encoded)
            results = [self._result(row, ids, slots, prompt_hash, output.logits[i, positions.index(ends[i]), :].float(), len(fixed), computed)
                       for i, (row, (ids, slots, prompt_hash)) in enumerate(zip(rows, encoded))]
            del output, branch
        timing = {"total_seconds": time.perf_counter() - started, "copy_seconds": copy_seconds, "state_forward_seconds": state_seconds,
                  "suffix_forward_seconds": suffix_seconds, "prefix_tokens": len(fixed), "computed_tokens": computed,
                  "batch_size": len(rows), "padded_suffix_tokens": len(rows) * len(layout["input_ids"][0])}
        return results, timing
