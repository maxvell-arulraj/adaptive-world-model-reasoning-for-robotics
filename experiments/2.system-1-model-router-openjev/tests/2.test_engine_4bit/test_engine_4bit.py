#!/usr/bin/env python3
"""Step 3 smoke test: OpenJev's own DecisionEngine with the 4-bit backbone patch.

Checks that ``openjev_4bit.patch_openjev()`` makes the unmodified upstream loader produce a
4-bit backbone, and that ``DecisionEngine.predict`` answers the upstream example request
(``original-openjev/examples/decision.json``, a customer-support routing question).

Everything is printed and written to ``test_engine_4bit_<timestamp>.log`` next to this file.

    .venv/bin/python tests/2.test_engine_4bit/test_engine_4bit.py [--model shenjunhao/OpenJev-4B | /path/to/artifact]
                                                                  [--execution-mode expanded|shared_prefix|auto]
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch

# openjev_4bit.py and the original-openjev/ clone are in the experiment folder, two levels above this file
EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENT_DIR))
import openjev_4bit as q

HERE = Path(__file__).resolve().parent
EXAMPLE = EXPERIMENT_DIR / "original-openjev" / "examples" / "decision.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=q.HF_REPO_ID)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution-mode", default="expanded", choices=["expanded", "shared_prefix", "auto"])
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = HERE / f"test_engine_4bit_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"OpenJev DecisionEngine 4-bit test, {datetime.datetime.now().isoformat(timespec='seconds')}")
    art = q.artifact_dir(args.model)
    log(f"artifact: {art}")
    log(f"execution mode requested: {args.execution_mode}")

    # 1. patch, then build the engine exactly like upstream's examples/infer.py
    q.patch_openjev(device=args.device)
    from openjev.runtime.engine import DecisionEngine

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    engine = DecisionEngine(str(art), device=args.device, execution_mode=args.execution_mode)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    backbone = engine.model.adapter.backbone
    n_4bit = sum(1 for m in backbone.modules() if m.__class__.__name__ == "Linear4bit")
    n_linear = sum(1 for m in backbone.modules()  # Linear4bit subclasses nn.Linear, so exclude it here
                   if isinstance(m, torch.nn.Linear) and m.__class__.__name__ != "Linear4bit")
    head_dtype = next(engine.model.head.parameters()).dtype
    log(f"engine load time: {load_s:.1f} s")
    log(f"backbone: {backbone.__class__.__name__}, Linear4bit layers: {n_4bit}, unquantized nn.Linear layers: {n_linear}, "
        f"device: {next(backbone.parameters()).device}")
    log(f"decision head dtype: {head_dtype}, execution mode used: {engine.execution_mode}")
    log(f"GPU memory after load: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log()

    # 2. upstream example request
    request = json.loads(EXAMPLE.read_text())
    log(f"request ({EXAMPLE.relative_to(HERE)}):")
    log(json.dumps(request, indent=2, ensure_ascii=False))
    for label in ["warm-up (1st predict)", "2nd predict", "3rd predict"]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = engine.predict(request)
        torch.cuda.synchronize()
        log(f"{label}: {1000 * (time.perf_counter() - t0):.1f} ms end to end, "
            f"model section {1000 * result['runtime']['seconds']:.1f} ms")
    log()
    log("response (last predict):")
    log(json.dumps(result, indent=2, ensure_ascii=False))
    log(f"GPU memory after predict: {json.dumps({k: round(v, 3) for k, v in q.gpu_memory().items()})}")
    log()
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
