# Test 2: SemIf's scorers and the fixed-prefix scorer

Runs SemIf's `direct`, `serial` and `shared` paths through the 4-bit patch on SemIf's example rows
(`original-semif/examples/decisions.jsonl`), then checks [goal_prefix.py](../../goal_prefix.py) against them, on a
state made of a fixed goal and a changing situation. The goal cache must give SemIf's exact prompt (same SHA-256) and
the same answers as a direct forward, and stay intact after another situation, so that test 7 compares the same
decisions at a lower cost.

[All tests](../README.md) · [Experiment README](../../README.md) · Previous: [test 1](../1.test_load_4bit/README.md) ·
Next: [test 3](../3.test_simple_use_case/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (setup in the experiment README); run from the experiment folder
#   tests/2.test_engine_4bit/test_engine_4bit.py -> the test script; prints everything and writes
#                                                   test_engine_4bit_<timestamp>.log in its own folder
# Optional: --model <Hugging Face id or local folder>, --revision <commit>, --device <device> (default cuda)
.venv/bin/python tests/2.test_engine_4bit/test_engine_4bit.py
```

## Results and omitted logs

- SemIf's three paths work: all three example rows get the expected answer, at 130 to 154 tokens in about 130 ms with
  `direct`.
- **The goal cache is safe**: SemIf's exact prompt, a probability gap of at most 0.00001 against a direct forward, and
  the cache left intact.
- Reordering the prompt (`situation_last`, the evidence after the question and the options) computes 39 of 193 tokens
  instead of 129 of 192, but it changes the output (probability gap 0.004 on this short goal).
- The first call on a new path is not a measure of latency (14 352 ms for the first `serial` cache miss, likely kernel
  compilation), which is why test 7 warms up each path before its cases.

The run log is not in the repository; the script recreates it.
