"""Load the OpenJev-4B backbone in 4-bit (NF4) with Transformers + BitsAndBytes.

Three public helpers:

- ``bnb_config()``          : the BitsAndBytesConfig used everywhere in this folder.
- ``load_backbone_4bit()``  : load only the Qwen3.5 backbone of the artifact, quantized,
                              directly on the GPU (used by the step-2 smoke test).
- ``patch_openjev()``       : monkeypatch so that OpenJev's own loader (``DecisionEngine``)
                              gets the same 4-bit backbone (used from step 3 on).

Why a patch is needed (README, section 1.1): OpenJev loads the backbone with
``Qwen3_5TextModel.from_pretrained(...)`` and then calls ``.to(device)`` on it.
BitsAndBytes quantizes during loading, on the GPU, and Transformers refuses
``.to()`` on a 4-bit model. The patch wraps ``from_pretrained`` on the class so
that it adds the quantization config and a GPU ``device_map``, and turns the
following ``.to(device)`` into a no-op when the target is the GPU the weights
already sit on.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import BitsAndBytesConfig

HF_REPO_ID = "shenjunhao/OpenJev-4B"


def bnb_config(compute_dtype: torch.dtype = torch.bfloat16) -> BitsAndBytesConfig:
    """4-bit NF4 weights, bf16 compute, double quantization of the block scales."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def artifact_dir(model: str = HF_REPO_ID) -> Path:
    """Local folder of the artifact: a directory path as is, or the Hugging Face cache snapshot."""
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def load_backbone_4bit(
    backbone_dir: str | Path,
    *,
    device: str = "cuda:0",
    compute_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
):
    """Load ``<artifact>/backbone`` as a 4-bit Qwen3_5TextModel placed on ``device``.

    Mirrors the ``from_pretrained`` call of OpenJev's adapter, plus ``quantization_config``
    and ``device_map``. Returns ``(model, load_seconds)``.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    t0 = time.perf_counter()
    model = Qwen3_5TextModel.from_pretrained(
        str(backbone_dir),
        dtype=compute_dtype,
        quantization_config=bnb_config(compute_dtype),
        device_map={"": device},
        attn_implementation=attn_implementation,
        local_files_only=True,
    )
    model.eval()
    return model, time.perf_counter() - t0


def _install_noop_to(model, device: str):
    """Make ``model.to(x)`` return ``model`` unchanged when ``x`` is the device it already lives on."""
    target = torch.device(device)
    original_to = model.to

    def patched_to(*args, **kwargs):
        wanted = args[0] if args else kwargs.get("device")
        if wanted is not None and torch.device(wanted) == target:
            return model
        return original_to(*args, **kwargs)  # anything else: let Transformers decide (and raise if needed)

    model.to = patched_to
    return model


def patch_openjev(device: str = "cuda:0", compute_dtype: torch.dtype = torch.bfloat16) -> None:
    """Patch ``Qwen3_5TextModel.from_pretrained`` so that OpenJev's loader yields a 4-bit backbone.

    Call once before building ``openjev.runtime.engine.DecisionEngine``. Idempotent.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    if getattr(Qwen3_5TextModel, "_openjev_4bit_patched", False):
        return
    original = Qwen3_5TextModel.from_pretrained.__func__  # unbound classmethod function

    def from_pretrained_4bit(cls, *args, **kwargs):
        kwargs.setdefault("quantization_config", bnb_config(compute_dtype))
        kwargs.setdefault("device_map", {"": device})
        kwargs["dtype"] = compute_dtype
        model = original(cls, *args, **kwargs)
        model.eval()
        return _install_noop_to(model, device)

    Qwen3_5TextModel.from_pretrained = classmethod(from_pretrained_4bit)
    Qwen3_5TextModel._openjev_4bit_patched = True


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
