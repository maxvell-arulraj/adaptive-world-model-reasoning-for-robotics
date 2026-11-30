"""Load stock Qwen3.5-4B in 4-bit (NF4) through SemIf's own loader.

Three public helpers:

- ``bnb_config()``    : the BitsAndBytesConfig used everywhere in this folder (same as the OpenJev experiment).
- ``patch_semif()``   : monkeypatch so that SemIf's loader (``load_causal_model``) gets a 4-bit model.
- ``load_model()``    : patch, check the linear-attention kernel, load, and return the model with its timing.

Why a patch is needed (setup in the README): SemIf loads ``Qwen3_5ForCausalLM`` in bf16, about 8 GB of weights, the
whole GPU, and its loader has no argument for a quantization config. The patch wraps ``from_pretrained`` on the class
so that it adds the config. SemIf already passes a GPU ``device_map`` and never calls ``.to()``, so nothing else is
needed, unlike OpenJev's loader. The upstream clone stays untouched.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import time

import torch
from transformers import BitsAndBytesConfig

HF_REPO_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # role direct_option_logits in original-semif/manifests/models.json


def bnb_config(compute_dtype: torch.dtype = torch.bfloat16) -> BitsAndBytesConfig:
    """4-bit NF4 weights, bf16 compute, double quantization of the block scales."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def patch_semif(compute_dtype: torch.dtype = torch.bfloat16) -> None:
    """Patch ``Qwen3_5ForCausalLM.from_pretrained`` so that SemIf's loader yields a 4-bit model. Idempotent."""
    import transformers

    cls = transformers.Qwen3_5ForCausalLM
    if getattr(cls, "_semif_4bit_patched", False):
        return
    original = cls.from_pretrained.__func__  # unbound classmethod function

    def from_pretrained_4bit(klass, *args, **kwargs):
        kwargs.setdefault("quantization_config", bnb_config(compute_dtype))
        return original(klass, *args, **kwargs)

    cls.from_pretrained = classmethod(from_pretrained_4bit)
    cls._semif_4bit_patched = True


def check_fla() -> dict:
    """Raise unless the delta rule runs on fla-core, the kernel of the OpenJev runtime.

    Transformers selects it by itself when the package is installed, and otherwise falls back to a much slower PyTorch
    reference path with only a warning, which would make the latency comparison meaningless.
    """
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

    kernel = inspect.getclosurevars(qwen.torch_chunk_gated_delta_rule).nonlocals.get("implementation")
    module = getattr(kernel, "__module__", "") or ""
    if not module.startswith("fla"):
        raise RuntimeError(f"the delta rule resolves to {module!r}, not to fla-core")
    return {"delta": f"fla-core-{importlib.metadata.version('fla-core')}", "norm": "transformers", "conv": "torch"}


def load_model(model: str = HF_REPO_ID, revision: str = REVISION, device: str = "cuda"):
    """Returns ``(model, tokenizer, metadata, load_seconds)``."""
    from semif_phase1.core import load_causal_model

    patch_semif()
    kernels = check_fla()
    t0 = time.perf_counter()
    loaded, tokenizer, metadata = load_causal_model(model, revision, device, "bfloat16")
    load_s = time.perf_counter() - t0
    return loaded, tokenizer, {**metadata, "quantization": "nf4-4bit-double-quant", "kernels": kernels}, load_s


def parameter_summary(model) -> dict:
    """Count parameters per storage dtype. 4-bit weights show up as ``uint8`` tensors holding 2 weights each."""
    counts: dict[str, int] = {}
    for p in model.parameters():
        n = p.numel()
        key = str(p.dtype).replace("torch.", "")
        if getattr(p, "quant_state", None) is not None:  # bitsandbytes Params4bit: packed, 2 weights per byte
            key = "nf4 (packed uint8)"
            n = n * 2
        counts[key] = counts.get(key, 0) + n
    return counts


def gpu_memory() -> dict:
    """Current and peak GPU memory of this process, in GiB (allocated = tensors, reserved = CUDA cache)."""
    gib = 1024**3
    return {
        "allocated_gib": torch.cuda.memory_allocated() / gib,
        "reserved_gib": torch.cuda.memory_reserved() / gib,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
    }
