# Test 2: upstream DecisionEngine through the 4-bit patch

**Question.** Once `patch_openjev()` of [openjev_4bit.py](../../openjev_4bit.py) is called, does OpenJev's own,
unmodified loader produce the 4-bit backbone of test 1, and does `DecisionEngine.predict` answer the upstream example
request correctly with the decision head and the `fla-core` kernels in place? The test also measures the engine load
time, the warm-up, the per-call latency and the GPU memory.

[All tests](../README.md) · [Experiment README](../../README.md) · Previous: [test 1](../1.test_load_4bit/README.md) ·
Next: [test 3](../3.test_simple_use_case/README.md) · [Results](../../RESULTS.md)

| | |
|---|---|
| Script | [test_engine_4bit.py](test_engine_4bit.py) |
| What runs | `openjev.runtime.engine.DecisionEngine` of the `original-openjev/` clone, built like upstream's `examples/infer.py`, after `patch_openjev()` |
| Request | upstream's `original-openjev/examples/decision.json`, a customer-support routing question unrelated to the robot: the `state` reports a card payment charged twice for one purchase, the `choice` question asks which team should handle it, and `Duplicate payment` is expected against `Unrecognized payment` and `Card delivery` |
| Venv | the experiment venv with the clone installed in editable mode and `fla-core==0.5.2` (setup of the [experiment README](../../README.md)) |

## What the test does

1. **Patch.** `patch_openjev()` replaces `Qwen3_5TextModel.from_pretrained` on the class: the replacement adds the NF4
   config of test 1 and `device_map={"": "cuda:0"}`, then makes the `.to(device)` that OpenJev's adapter calls next a
   no-op, since Transformers refuses `.to()` on a 4-bit model. The clone is not modified.
2. **Build the engine** (`DecisionEngine(artifact, device="cuda:0", execution_mode=...)`, timed between
   `torch.cuda.synchronize()` calls), then count the `Linear4bit` modules of the backbone and any plain `nn.Linear`
   left, and read the dtype of the decision head.
3. **Answer the request three times** with `engine.predict(request)`, logging the end-to-end time and the time OpenJev
   reports for its model section (`runtime.seconds`); the first call carries the warm-up. The full response of the
   last call (probabilities, confidence, token usage, runtime flags) and the GPU memory close the log.

## How to run

```bash
# Command Breakdown:
# .venv/bin/python tests/2.test_engine_4bit/test_engine_4bit.py
#                     -> run from the experiment folder with the experiment venv: patch, build the engine, answer the
#                        upstream example three times, print the answer, timings, token usage and GPU memory
#   --model ID|DIR    -> optional: Hugging Face id (default shenjunhao/OpenJev-4B) or a local artifact folder
#   --device cuda:0   -> optional: the GPU of the backbone and the head (default cuda:0)
#   --execution-mode expanded|shared_prefix|auto
#                     -> optional: expanded (default) is upstream's reference path; shared_prefix computes the state
#                        once and reuses its cache for every option; auto lets OpenJev choose
.venv/bin/python tests/2.test_engine_4bit/test_engine_4bit.py
```

Everything printed is also written to `test_engine_4bit_<timestamp>.log` in this folder (git-ignored), including the
token usage that OpenJev reports (`input_tokens`, `expanded_input_tokens`, `executed_input_tokens`,
`reused_prefix_tokens`, and `output_tokens`, always 0 since nothing is generated).

## Reading the output

- **Warm-up.** The first `predict` compiles the `fla-core` Triton kernels. With an empty Triton cache
  (`~/.triton/cache`) it takes far longer than once the cache is filled, so a router should send one dummy request at
  start-up.
- **Uncalibrated probabilities.** `calibration.json` of the release says the temperature was never fitted, and
  `confidence` is a normalized entropy: a probability close to 1 means "decisive", not "rarely wrong".
- **The patch relies on internals**: the signature of `Qwen3_5TextModel.from_pretrained` and the adapter's
  `from_pretrained(...).to(device)` sequence. After any change of `transformers` or of the clone, the `Linear4bit` and
  unquantized counts in the log are the check to repeat.
- The Transformers warning about `causal-conv1d` is expected: upstream keeps the short convolution in PyTorch.
