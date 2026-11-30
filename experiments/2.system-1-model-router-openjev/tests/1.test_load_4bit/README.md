# Test 1: OpenJev-4B backbone in 4-bit, one forward pass

**Question.** The Qwen3.5-4B text backbone of OpenJev-4B is released in bf16 (8.4 GB on disk), more than an 8 GB GPU
holds. Does it fit when loaded in 4-bit NF4 with Transformers + BitsAndBytes only, and does it run a forward pass with
sane outputs? Nothing else in the experiment runs unless it does.

[All tests](../README.md) · [Experiment README](../../README.md) · Next: [test 2](../2.test_engine_4bit/README.md) · [Results](../../RESULTS.md)

| | |
|---|---|
| Script | [test_load_4bit.py](test_load_4bit.py) |
| Code under test | `load_backbone_4bit()` and `bnb_config()` of [openjev_4bit.py](../../openjev_4bit.py) |
| What is loaded | `backbone/` of `shenjunhao/OpenJev-4B`, from the Hugging Face cache; no decision head, no OpenJev runtime |
| Venv | the experiment venv with torch, `transformers==5.12.1`, bitsandbytes and accelerate (setup of the [experiment README](../../README.md)); the OpenJev package is not needed |

## What the test does

1. **Load.** `Qwen3_5TextModel.from_pretrained(<artifact>/backbone, ...)` with the config below and
   `device_map={"": "cuda:0"}`: the weights are quantized while they are read and land directly on the GPU. The load
   is timed around the whole call, followed by `torch.cuda.synchronize()`.

   | BitsAndBytes setting | Value | Effect |
   |---|---|---|
   | `load_in_4bit` | `True` | every `nn.Linear` becomes a `Linear4bit`; the embedding table and the norms stay in bf16 |
   | `bnb_4bit_quant_type` | `nf4` | 16 levels spaced for normally distributed weights, one scale per block of 64 weights |
   | `bnb_4bit_compute_dtype` | `bfloat16` | weights are unpacked to bf16 before each matrix multiply, the compute type of the release |
   | `bnb_4bit_use_double_quant` | `True` | the per-block scales are themselves quantized to 8 bits |

2. **Memory.** Read after the load and after the forward passes, from PyTorch's allocator (allocated, reserved and
   their peaks) and from `nvidia-smi` (the whole process, CUDA context included).
3. **Forward passes.** One 25-token sentence, "The cube rests on the table directly below the robot gripper. The
   gripper is 10 cm above the cube.", goes through the backbone three times (`torch.inference_mode()`,
   `use_cache=False`), each pass timed between two `torch.cuda.synchronize()` calls; the first one carries the
   warm-up. Each pass checks the shape (1, tokens, 2560), dtype and finiteness of the last hidden states.

## How to run

Requirements: a CUDA GPU (the script exits otherwise) and the artifact in the Hugging Face cache, read with
`local_files_only=True` (no download; see the cache note of the experiment README).

```bash
# Command Breakdown:
# .venv/bin/python   -> the experiment venv's Python, run from the experiment folder (no activation needed)
#   tests/1.test_load_4bit/test_load_4bit.py -> load the backbone in 4-bit, then print the versions, the load time, the
#                       parameter dtypes, the GPU memory and the three forward passes
#   --model ID|DIR   -> optional: Hugging Face id (default shenjunhao/OpenJev-4B) or a local artifact folder
#   --device cuda:0  -> optional: the GPU that receives the weights (default cuda:0)
.venv/bin/python tests/1.test_load_4bit/test_load_4bit.py
```

Everything printed is also written to `test_load_4bit_<timestamp>.log` in this folder (git-ignored), including the
parameter count per storage dtype (4-bit weights show as `uint8` tensors, two weights each) and hidden-state statistics.

## Reading the output

- Without `fla-core`, Transformers prints `The fast path is not available ... Falling back to torch implementation` and
  runs the 24 linear-attention layers in plain PyTorch, so the forward times are not those of the stack of test 2 on.
- A load right after the download reads the files from the OS page cache; a cold load from disk takes longer.
- The checks show that the quantized model runs, not how close it stays to the bf16 release: the bf16 backbone does
  not fit on the GPU, so neither this test nor any later one has a bf16 baseline.
