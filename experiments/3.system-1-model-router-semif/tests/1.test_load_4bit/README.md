# Test 1: Qwen3.5-4B in 4-bit through SemIf's loader

Checks that stock Qwen3.5-4B, with its output layer, fits on the 8 GB GPU in 4-bit and runs a forward pass, on the
unmodified SemIf loader with the patch of [semif_4bit.py](../../semif_4bit.py). It also checks what SemIf relies on:
the linear-attention layers run on fla-core, the last-position logits are finite and have the expected size, and the
answer letters A to P are single tokens.

[All tests](../README.md) · [Experiment README](../../README.md) · Next: [test 2](../2.test_engine_4bit/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (setup in the experiment README); run from the experiment folder
#   tests/1.test_load_4bit/test_load_4bit.py -> the test script; prints everything and writes
#                                               test_load_4bit_<timestamp>.log in its own folder
# Optional: --model <Hugging Face id or local folder> (default Qwen/Qwen3.5-4B), --revision <commit> (default: the
#   commit pinned by SemIf), --device <device> (default cuda)
.venv/bin/python tests/1.test_load_4bit/test_load_4bit.py
```

The run used torch 2.10.0+cu128, transformers 5.17.0 and bitsandbytes 0.50.2 on an NVIDIA RTX 2000 Ada Generation
Laptop GPU (7.62 GiB). The warning `causal_conv1d_fn is falling back to its reference PyTorch implementation` is
expected: as in the OpenJev runtime, only the delta rule uses fla-core.

## Results and omitted logs

- **Works.** 2.9 GiB of weights, 3.5 GB in use after a forward pass (3 508 MiB in `nvidia-smi`), load time 9.8 s.
- 3.57 billion parameters in NF4, 0.64 billion in bf16 (embedding table tied with the output layer, norms).
- Next forwards of 25 tokens: 80.6 and 82.7 ms. The first forward of a process is much slower: 37 100 ms on the first
  run, then about 1 to 1.5 s in the following processes, consistent with kernels kept in a disk cache.
- The logits have 248 320 finite values at the last position, and the answer letters A to P are single tokens (ids 32
  to 47).

The run log is not in the repository; the script recreates it.
