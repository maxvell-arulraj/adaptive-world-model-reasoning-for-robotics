"""LeWM (the pretrained OGBench single-cube checkpoint) rebuilt from the blocks of ``model-leworld-model/original-lewm``.

* Model: ``jepa.JEPA`` (encode, predict, rollout, criterion, get_cost) with ``module.ARPredictor``, ``module.Embedder``
  and ``module.MLP`` of the clone, and the ViT-tiny encoder of ``stable_pretraining.backbone.utils.vit_hf`` (a
  ``transformers.ViTModel``: hidden 192, 12 layers, 3 heads, MLP 768, patch 14, image 224, no pooling layer, no mask
  token). Sizes are read from the checkpoint's ``config.json``; ``weights.pt`` is the state dict of the HF mirror
  ``quentinll/lewm-cube``.
* Key remap: the checkpoint was saved with ``transformers`` 4.57 (ViT layers named ``encoder.layer.N.attention.
  attention.query`` ...), the router venv runs ``transformers`` 5.12 (``layers.N.attention.q_proj`` ...). The remap is
  a one-to-one renaming of the 198 encoder tensors; the load is strict (no missing or unexpected key, shapes checked).
* Inputs as in LeWM training and evaluation: frames 224 x 224 RGB scaled to [0, 1] and normalized with the ImageNet
  statistics; actions z-scored per dimension with the mean and standard deviation of the ``action`` column of
  ``cube_single_expert.h5`` (``config/lewm_action_stats.json``, ``prepare_action_stats.py``), five consecutive actions
  concatenated time-major into one 25-value block (frameskip 5).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import paths

IMAGENET_MEAN = (0.485, 0.456, 0.406)      # stable_pretraining.data.dataset_stats.ImageNet
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_SIZES = {"tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3}}
FRAMESKIP = 5
ACTION_DIM = 5

# transformers 4.x ViT layer names -> 5.x names (per layer N)
_VIT_RENAME = [
    (r"^encoder\.layer\.(\d+)\.attention\.attention\.query\.", r"layers.\1.attention.q_proj."),
    (r"^encoder\.layer\.(\d+)\.attention\.attention\.key\.", r"layers.\1.attention.k_proj."),
    (r"^encoder\.layer\.(\d+)\.attention\.attention\.value\.", r"layers.\1.attention.v_proj."),
    (r"^encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"layers.\1.attention.o_proj."),
    (r"^encoder\.layer\.(\d+)\.intermediate\.dense\.", r"layers.\1.mlp.fc1."),
    (r"^encoder\.layer\.(\d+)\.output\.dense\.", r"layers.\1.mlp.fc2."),
    (r"^encoder\.layer\.(\d+)\.layernorm_before\.", r"layers.\1.layernorm_before."),
    (r"^encoder\.layer\.(\d+)\.layernorm_after\.", r"layers.\1.layernorm_after."),
]


def lewm_blocks():
    """The two source files of the LeWM clone, imported under unique names."""
    module = paths.load_by_path("lewm_module", paths.LEWM_CLONE / "module.py")
    jepa = paths.load_by_path("lewm_jepa", paths.LEWM_CLONE / "jepa.py")
    return module, jepa


def remap_encoder_keys(state: dict, target_keys: set[str]) -> dict:
    """Rename the encoder tensors of a transformers-4 ViT state dict to the names of the installed ViTModel."""
    if all(k in target_keys for k in state):
        return dict(state)
    out = {}
    for k, v in state.items():
        new = k
        for pat, rep in _VIT_RENAME:
            new2 = re.sub(pat, rep, new)
            if new2 != new:
                new = new2
                break
        out[new] = v
    return out


def build_encoder(cfg: dict) -> nn.Module:
    from transformers import ViTConfig, ViTModel

    size = VIT_SIZES[cfg["size"]]
    vc = ViTConfig(**size, intermediate_size=4 * size["hidden_size"], image_size=cfg["image_size"], patch_size=cfg["patch_size"])
    model = ViTModel(vc, add_pooling_layer=False, use_mask_token=bool(cfg.get("use_mask_token", False)))
    model.config.interpolate_pos_encoding = True
    return model


def _kwargs(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


class ActionNormalizer:
    """Z-score of the 5-value OGBench action (LeWM training normalizer) and the 25-value block layout."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)

    @classmethod
    def load(cls, path: Path = paths.CONFIG_DIR / "lewm_action_stats.json") -> "ActionNormalizer":
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["std"])

    def to_blocks(self, actions: np.ndarray) -> np.ndarray:
        """(T*5, 5) raw actions -> (T, 25) normalized blocks."""
        a = (np.asarray(actions, np.float32) - self.mean) / self.std
        return a.reshape(-1, FRAMESKIP * ACTION_DIM)

    def from_blocks(self, blocks: np.ndarray) -> np.ndarray:
        """(T, 25) normalized blocks -> (T*5, 5) raw actions (not clipped)."""
        a = np.asarray(blocks, np.float32).reshape(-1, ACTION_DIM)
        return a * self.std + self.mean


class LeWorldModel:
    """The JEPA of the clone with the pretrained cube weights, in eval mode, gradients off."""

    def __init__(self, checkpoint_dir: Path = paths.LEWM_CHECKPOINT, device: str = "cuda", action_stats: Path | None = None):
        checkpoint_dir = Path(checkpoint_dir)
        cfg = json.loads((checkpoint_dir / "config.json").read_text())
        module, jepa = lewm_blocks()
        encoder = build_encoder(_kwargs(cfg["encoder"]))
        predictor = module.ARPredictor(**_kwargs(cfg["predictor"]))
        action_encoder = module.Embedder(**_kwargs(cfg["action_encoder"]))
        proj = [module.MLP(**{**_kwargs(cfg[k]), "norm_fn": nn.BatchNorm1d}) for k in ("projector", "pred_proj")]
        self.model = jepa.JEPA(encoder, predictor, action_encoder, projector=proj[0], pred_proj=proj[1])
        state = torch.load(checkpoint_dir / "weights.pt", map_location="cpu", weights_only=True)
        enc_target = set(encoder.state_dict().keys())
        enc_orig = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
        enc_state = remap_encoder_keys(enc_orig, enc_target)
        full = {**{f"encoder.{k}": v for k, v in enc_state.items()}, **{k: v for k, v in state.items() if not k.startswith("encoder.")}}
        result = self.model.load_state_dict(full, strict=True)
        self.load_report = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys), "tensors": len(full),
                            "encoder_tensors": len(enc_orig), "encoder_renamed": len(set(enc_orig) - set(enc_state))}
        self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.config = cfg
        self.checkpoint_dir = checkpoint_dir
        self.history_size = int(cfg["predictor"]["num_frames"])
        self.action_block_dim = int(cfg["action_encoder"]["input_dim"])
        assert self.action_block_dim == FRAMESKIP * ACTION_DIM, self.action_block_dim
        self.normalizer = ActionNormalizer.load(action_stats) if action_stats else ActionNormalizer.load()
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def preprocess(self, frames: np.ndarray) -> torch.Tensor:
        """(N, 224, 224, 3) uint8 -> (N, 3, 224, 224) normalized float (the LeWM image transform)."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (x - self._mean) / self._std

    @torch.inference_mode()
    def embed(self, frames: np.ndarray) -> torch.Tensor:
        """(N, 224, 224, 3) uint8 -> (N, 192) embeddings (CLS token through the projector)."""
        info = {"pixels": self.preprocess(frames).unsqueeze(1)}
        return self.model.encode(info)["emb"][:, 0]

    @torch.inference_mode()
    def predict_next(self, emb_history: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        """One predictor step: (B, T, 192) embeddings and (B, T, 25) normalized action blocks -> (B, 192) next embedding."""
        act_emb = self.model.action_encoder(blocks)
        hs = self.history_size
        return self.model.predict(emb_history[:, -hs:], act_emb[:, -hs:])[:, -1]

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        """``JEPA.get_cost`` of the clone (encode goal and start, roll out the candidates, last-step latent MSE)."""
        return self.model.get_cost(info, candidates)
