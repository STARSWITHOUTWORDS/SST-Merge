"""Minimal open_clip helpers: the pre-trained (zero-shot) template state dict and
a task-vector delta. Kept tiny so the package does not depend on any fork.

The template is the OpenAI-pretrained CLIP in open_clip layout, with keys prefixed
``model.`` to match the ``ImageEncoder`` convention the converter expects
(``model.visual.*``). SST tracks weights in this layout (attention q/k/v
concatenated into ``in_proj``), which is what the paper numbers were produced in.
"""

from __future__ import annotations

from typing import Dict

import torch

# our model name -> open_clip architecture name (OpenAI pretrained)
OPENCLIP_ARCH = {"ViT-B-32": "ViT-B-32", "ViT-B-16": "ViT-B-16", "ViT-L-14": "ViT-L-14"}


def load_template(model: str) -> Dict[str, torch.Tensor]:
    """OpenAI-pretrained CLIP state dict in ImageEncoder (``model.*``) layout.

    The text *transformer* tower (``model.transformer.*``) is dropped, matching
    the image-encoder checkpoints used to produce the paper's numbers. This is
    essential for exact reproduction: were the text tower kept, its 2-D weight
    matrices would be tracked as spurious subspace layers and would perturb the
    global rank budget shared across tracked layers.
    """
    import open_clip

    clip, _, _ = open_clip.create_model_and_transforms(OPENCLIP_ARCH[model], pretrained="openai")
    return {
        "model." + k: v.clone()
        for k, v in clip.state_dict().items()
        if not k.startswith("transformer.")
    }


class TaskVector:
    """Fine-tuning delta ``ft - ptm`` over shared floating-point parameters.

    Mirrors the delta the mergers consume: integer buffers are skipped and only
    keys present in both state dicts are kept.
    """

    def __init__(self, ptm: Dict[str, torch.Tensor], ft: Dict[str, torch.Tensor]):
        self.vector = {
            k: (ft[k] - ptm[k])
            for k in ptm
            if k in ft and torch.is_floating_point(ptm[k])
        }
