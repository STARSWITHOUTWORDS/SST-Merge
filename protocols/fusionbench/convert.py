"""Exact conversion between FusionBench (HF ``CLIPVisionModel``) checkpoints and
open_clip ``ImageEncoder`` state dicts.

Why this bridge is required for reproduction: SST tracks each 2-D weight matrix in
its own subspace. In the open_clip layout the attention projection is a single
concatenated ``in_proj`` matrix (``3d x d``), whereas HF stores separate q/k/v
matrices (``d x d`` each). The paper's numbers were produced in the open_clip
layout, so experts must be converted to that layout before merging. Every tensor
is a pure rename except q/k/v, which are concatenated into ``in_proj`` (and split
back); ``visual.proj`` is not present in ``CLIPVisionModel`` (FusionBench
fine-tunes the vision tower only) and is taken from the template, i.e. its task
vector is exactly zero -- matching the released experts.
"""

from __future__ import annotations

import re
from typing import Dict

import torch

# our model name -> HuggingFace CLIP vision repo stem
HF_NAME = {
    "ViT-B-32": "clip-vit-base-patch32",
    "ViT-B-16": "clip-vit-base-patch16",
    "ViT-L-14": "clip-vit-large-patch14",
}

_P = "model.visual."      # open_clip ImageEncoder visual prefix
_V = "vision_model."      # HF CLIPVisionModel prefix

_SIMPLE = {
    "class_embedding": "embeddings.class_embedding",
    "conv1.weight": "embeddings.patch_embedding.weight",
    "positional_embedding": "embeddings.position_embedding.weight",
    "ln_pre.weight": "pre_layrnorm.weight", "ln_pre.bias": "pre_layrnorm.bias",
    "ln_post.weight": "post_layernorm.weight", "ln_post.bias": "post_layernorm.bias",
}
_BLOCK = {
    "ln_1": "layer_norm1", "ln_2": "layer_norm2", "attn.out_proj": "self_attn.out_proj",
    "mlp.c_fc": "mlp.fc1", "mlp.c_proj": "mlp.fc2",
}


def _snapshot_dir(repo_dir: str) -> str:
    """First snapshot directory inside an offline HF hub cache repo."""
    import os
    snaps = os.path.join(repo_dir, "snapshots")
    return os.path.join(snaps, sorted(os.listdir(snaps))[0])


def hf_to_ours(hf_sd: Dict[str, torch.Tensor], template: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """open_clip ImageEncoder state dict = ``template`` with every visual tensor
    replaced by the corresponding HF tensor (q/k/v concatenated into ``in_proj``)."""
    out = {k: v.clone() for k, v in template.items()}
    used = set()

    def put(ours, hf_key):
        assert out[_P + ours].shape == hf_sd[_V + hf_key].shape, (ours, hf_key)
        out[_P + ours] = hf_sd[_V + hf_key].to(out[_P + ours].dtype).clone()
        used.add(_V + hf_key)

    for ours, hf_key in _SIMPLE.items():
        put(ours, hf_key)
    n_layers = 1 + max(int(m.group(1)) for k in hf_sd
                       if (m := re.match(r"vision_model\.encoder\.layers\.(\d+)\.", k)))
    for i in range(n_layers):
        b, h = f"transformer.resblocks.{i}.", f"encoder.layers.{i}."
        for ours, hf_key in _BLOCK.items():
            for s in ("weight", "bias"):
                put(f"{b}{ours}.{s}", f"{h}{hf_key}.{s}")
        for s in ("weight", "bias"):
            qkv = [_V + f"{h}self_attn.{x}_proj.{s}" for x in "qkv"]
            cat = torch.cat([hf_sd[k] for k in qkv], dim=0)
            assert out[_P + f"{b}attn.in_proj_{s}"].shape == cat.shape
            out[_P + f"{b}attn.in_proj_{s}"] = cat.to(out[_P + f"{b}attn.in_proj_{s}"].dtype).clone()
            used.update(qkv)
    left = set(hf_sd) - used - {_V + "embeddings.position_ids"}
    assert not left, f"unmapped HF keys: {sorted(left)[:5]}"
    return out


def ours_to_hf(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """HF ``CLIPVisionModel`` state dict from an open_clip ImageEncoder state dict
    (``in_proj`` split back into q/k/v; ``visual.proj`` dropped)."""
    out = {_V + h: sd[_P + o].clone() for o, h in _SIMPLE.items()}
    n_layers = 1 + max(int(m.group(1)) for k in sd
                       if (m := re.match(r"model\.visual\.transformer\.resblocks\.(\d+)\.", k)))
    for i in range(n_layers):
        b, h = f"transformer.resblocks.{i}.", f"encoder.layers.{i}."
        for o, hk in _BLOCK.items():
            for s in ("weight", "bias"):
                out[_V + f"{h}{hk}.{s}"] = sd[_P + f"{b}{o}.{s}"].clone()
        for s in ("weight", "bias"):
            for x, part in zip("qkv", sd[_P + f"{b}attn.in_proj_{s}"].chunk(3, dim=0)):
                out[_V + f"{h}self_attn.{x}_proj.{s}"] = part.clone()
    return out


def load_expert(model: str, fb_task: str, local_cache: str = None) -> Dict[str, torch.Tensor]:
    """HF state dict of the FusionBench expert ``tanganke/<model>_<fb_task>``.

    By default the checkpoint is downloaded (and cached) from the HuggingFace Hub.
    Pass ``local_cache`` to read from an offline HF hub cache directory instead.
    """
    from safetensors.torch import load_file

    if local_cache is not None:
        import os
        repo_dir = os.path.join(local_cache, f"models--tanganke--{HF_NAME[model]}_{fb_task}")
        path = os.path.join(_snapshot_dir(repo_dir), "model.safetensors")
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(f"tanganke/{HF_NAME[model]}_{fb_task}", "model.safetensors")
    return load_file(path)
