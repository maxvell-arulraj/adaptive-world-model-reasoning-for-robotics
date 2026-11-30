#!/usr/bin/env python3
"""Step 2 smoke test: load the OpenJev-4B backbone in 4-bit and run one forward pass.

Only Transformers + BitsAndBytes are used here (the OpenJev package comes in step 3).
The test checks that:

1. the quantized backbone fits on the GPU, and how much VRAM it takes;
2. a forward pass works (first pass = warm-up, second pass = steady state);
3. the hidden states are finite and have the expected shape (hidden size 2560).

Everything is printed and also written to ``test_load_4bit_<timestamp>.log`` next to this file.

    .venv/bin/python tests/1.test_load_4bit/test_load_4bit.py [--model shenjunhao/OpenJev-4B | /path/to/artifact] [--device cuda:0]
"""

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

# openjev_4bit.py is in the experiment folder, two levels above this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import openjev_4bit as q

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
    parser.add_argument("--model", default=q.HF_REPO_ID, help="Hugging Face id (read from the cache) or local artifact dir")
    parser.add_argument("--device", default="cuda:0")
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

    art = q.artifact_dir(args.model)
    log(f"OpenJev-4B 4-bit load test, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"artifact: {art}")
    log(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, "
        f"bitsandbytes {bitsandbytes.__version__}")
    log(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
    log(f"nvidia-smi before load: {nvidia_smi_used_mib()}")
    log(f"quantization: {q.bnb_config().to_dict()}")
    log()

    # 1. load
    torch.cuda.reset_peak_memory_stats()
    model, load_s = q.load_backbone_4bit(art / "backbone", device=args.device)
    torch.cuda.synchronize()
    mem_after_load = q.gpu_memory()
    log(f"load time: {load_s:.1f} s (disk -> quantized weights on {args.device})")
    log(f"parameters by storage dtype: {json.dumps(q.parameter_summary(model))}")
    log(f"GPU memory after load: {json.dumps({k: round(v, 3) for k, v in mem_after_load.items()})}")
    log(f"nvidia-smi after load: {nvidia_smi_used_mib()}")
    log(f"attention implementation: {model.config._attn_implementation}")
    first_linear = next(m for m in model.modules() if m.__class__.__name__ == "Linear4bit")
    log(f"example quantized layer: {first_linear.__class__.__name__}, weight dtype {first_linear.weight.dtype}, "
        f"quant type {first_linear.weight.quant_state.quant_type}")
    log()

    # 2. forward passes
    tokenizer = AutoTokenizer.from_pretrained(art / "tokenizer", local_files_only=True)
    enc = tokenizer(TEXT, return_tensors="pt").to(args.device)
    log(f"input: {TEXT!r}")
    log(f"tokens: {enc['input_ids'].shape[1]}")
    for label in ["warm-up (1st forward, kernel compilation)", "2nd forward", "3rd forward"]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(**enc, use_cache=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        h = out.last_hidden_state
        log(f"{label}: {dt * 1000:.1f} ms, hidden states {tuple(h.shape)} {h.dtype}, "
            f"finite={bool(torch.isfinite(h).all())}, mean={h.float().mean():.4f}, std={h.float().std():.4f}")
    mem_after_fwd = q.gpu_memory()
    log(f"GPU memory after forward: {json.dumps({k: round(v, 3) for k, v in mem_after_fwd.items()})}")
    log(f"nvidia-smi after forward: {nvidia_smi_used_mib()}")
    log()
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
