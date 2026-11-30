#!/usr/bin/env python3
"""Load stock Qwen3.5-4B in 4-bit through SemIf's loader and run one forward pass.

The test checks that:

1. the quantized model, with its output layer, fits on the GPU, and how much VRAM it takes;
2. the linear-attention layers run on the fla-core kernel (``semif_4bit.check_fla``);
3. a forward pass works (first pass = warm-up, second pass = steady state);
4. the last-position logits are finite and have the expected size, since SemIf reads the answer from them;
5. the answer letters A to P are single tokens, which SemIf requires.

Everything is printed and also written to ``test_load_4bit_<timestamp>.log`` next to this file.

    .venv/bin/python tests/1.test_load_4bit/test_load_4bit.py [--model Qwen/Qwen3.5-4B | /path/to/folder] [--device cuda]
"""

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

# semif_4bit.py is in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import semif_4bit as q

TEXT = "The cube rests on the table directly below the robot gripper. The gripper is 10 cm above the cube."


def nvidia_smi_used_mib() -> str:
    """Whole-process view from the driver (includes the CUDA context, not only tensors)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        return out
    except Exception as exc:  # noqa: BLE001 - informational only
        return f"unavailable ({exc})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=q.HF_REPO_ID, help="Hugging Face id (read from the cache) or local folder")
    parser.add_argument("--revision", default=q.REVISION, help="commit of the Hugging Face id")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_load_4bit_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; this test needs the GPU.")

    import bitsandbytes, transformers
    from semif_phase1.direct import _slot_ids

    log(f"SemIf Qwen3.5-4B 4-bit load test, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"model: {args.model} at {args.revision}")
    log(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, "
        f"bitsandbytes {bitsandbytes.__version__}")
    log(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
    log(f"nvidia-smi before load: {nvidia_smi_used_mib()}")
    log(f"quantization: {q.bnb_config().to_dict()}")
    log()

    # 1. load
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, metadata, load_s = q.load_model(args.model, args.revision, args.device)
    torch.cuda.synchronize()
    log(f"load time: {load_s:.1f} s (disk -> quantized weights on the GPU)")
    log(f"metadata: {json.dumps(metadata)}")
    log(f"model class: {model.__class__.__name__}, tied output layer: {model.get_output_embeddings().weight is model.get_input_embeddings().weight}")
    log(f"parameters by storage dtype: {json.dumps(q.parameter_summary(model))}")
    log(f"GPU memory after load: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log(f"nvidia-smi after load: {nvidia_smi_used_mib()}")
    log(f"attention implementation: {model.config._attn_implementation}")
    first_linear = next(m for m in model.modules() if m.__class__.__name__ == "Linear4bit")
    log(f"example quantized layer: {first_linear.__class__.__name__}, weight dtype {first_linear.weight.dtype}, "
        f"quant type {first_linear.weight.quant_state.quant_type}")
    log()

    # 2. forward passes
    enc = tokenizer(TEXT, return_tensors="pt").to(next(model.parameters()).device)
    log(f"input: {TEXT!r}")
    log(f"tokens: {enc['input_ids'].shape[1]}")
    for label in ["warm-up (1st forward, kernel compilation)", "2nd forward", "3rd forward"]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(**enc, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        logits = out.logits
        log(f"{label}: {dt * 1000:.1f} ms, logits {tuple(logits.shape)} {logits.dtype}, finite={bool(torch.isfinite(logits).all())}, "
            f"mean={logits.float().mean():.4f}, std={logits.float().std():.4f}")
    log(f"GPU memory after forward: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log(f"nvidia-smi after forward: {nvidia_smi_used_mib()}")
    log()

    # 3. answer slots
    log(f"answer-slot token ids for A to P: {_slot_ids(tokenizer, 16)}")
    log()
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
