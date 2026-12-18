"""FusionBench evaluation protocol for CLIP vision encoders.

TALL20 test sets, FusionBench zero-shot heads and ``CLIPProcessor`` preprocessing,
all taken from the installed ``fusion_bench`` package so the protocol matches the
published FusionBench tables. Dataloader settings follow the
``CLIPVisionModelTaskPool`` template (batch 128, no shuffle). Preprocessed test
sets are cached in RAM (exact float32) until :meth:`FBEvaluator.release`; callers
should loop task by task to bound memory.

Datasets and the base CLIP are obtained from the HuggingFace Hub by default; pass
``local_cache`` to read from an offline HF hub cache instead.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from .convert import HF_NAME, _snapshot_dir

# our task name -> (fusion_bench task name, load_dataset args, split)
TASKS = {
    "SUN397": ("sun397", ("tanganke/sun397",), "test"),
    "Cars": ("stanford-cars", ("tanganke/stanford_cars",), "test"),
    "RESISC45": ("resisc45", ("tanganke/resisc45",), "test"),
    "EuroSAT": ("eurosat", ("tanganke/eurosat",), "test"),
    "SVHN": ("svhn", ("svhn", "cropped_digits"), "test"),
    "GTSRB": ("gtsrb", ("tanganke/gtsrb",), "test"),
    "MNIST": ("mnist", ("mnist",), "test"),
    "DTD": ("dtd", ("tanganke/dtd",), "test"),
    "Flowers102": ("oxford_flowers102", ("dpdl-benchmark/oxford_flowers102",), "test"),
    "PCAM": ("pcam", ("1aurent/PatchCamelyon",), "test"),
    "FER2013": ("fer2013", None, "test"),
    "OxfordIIITPet": ("oxford-iiit-pet", ("timm/oxford-iiit-pet",), "test"),
    "STL10": ("stl10", ("tanganke/stl10",), "test"),
    "CIFAR100": ("cifar100", ("tanganke/cifar100",), "test"),
    "CIFAR10": ("cifar10", ("tanganke/cifar10",), "test"),
    "Food101": ("food101", ("ethz/food101",), "validation"),
    "FashionMNIST": ("fashion_mnist", ("zalando-datasets/fashion_mnist",), "test"),
    "EMNIST": ("emnist_letters", ("tanganke/emnist_letters",), "test"),
    "KMNIST": ("kmnist", ("tanganke/kmnist",), "test"),
    "RenderedSST2": ("rendered-sst2", ("nateraw/rendered-sst2",), "test"),
}


class FBEvaluator:
    """FusionBench-protocol top-1 evaluator for an HF CLIP vision encoder."""

    def __init__(self, model: str = "ViT-B-32", device: str = "cuda",
                 cache: bool = True, num_workers: int = 16, local_cache: Optional[str] = None):
        from fusion_bench.models.hf_clip import HFCLIPClassifier
        from fusion_bench.tasks.clip_classification import get_classnames_and_templates
        from transformers import CLIPModel, CLIPProcessor

        self.model, self.device, self.cache, self.num_workers = model, device, cache, num_workers
        if local_cache is not None:
            src = _snapshot_dir(os.path.join(local_cache, f"models--openai--{HF_NAME[model]}"))
            kw = {"local_files_only": True}
        else:
            src, kw = f"openai/{HF_NAME[model]}", {}
        self.processor = CLIPProcessor.from_pretrained(src, **kw)
        clip = CLIPModel.from_pretrained(src, **kw)
        self.classifier = HFCLIPClassifier(clip, self.processor).to(device).eval()
        self.base_vision = {k: v.detach().clone()
                            for k, v in self.classifier.clip_model.vision_model.state_dict().items()}
        self._heads, self._data = {}, {}
        self._get_ct = get_classnames_and_templates

    def _head(self, task):
        if task not in self._heads:
            cn, tpl = self._get_ct(TASKS[task][0])
            self.classifier.set_classification_task(cn, tpl)
            self._heads[task] = self.classifier.zeroshot_weights.detach().clone()
        return self._heads[task]

    def _dataset(self, task):
        from datasets import load_dataset
        from fusion_bench.dataset.clip_dataset import CLIPDataset
        from fusion_bench.dataset.fer2013 import load_fer2013

        _, args, split = TASKS[task]
        ds = load_fer2013(split=split) if args is None else load_dataset(*args, split=split)
        return CLIPDataset(ds, self.processor)

    def _batches(self, task):
        if task in self._data:
            return self._data[task]
        loader = torch.utils.data.DataLoader(
            self._dataset(task), batch_size=128, num_workers=self.num_workers,
            pin_memory=not self.cache, shuffle=False, drop_last=False)
        if not self.cache:
            return loader
        # clone out of the workers' shared memory before caching
        self._data[task] = [(x.clone(), torch.as_tensor(y).clone()) for x, y in loader]
        return self._data[task]

    def release(self, task):
        self._data.pop(task, None)

    def set_vision(self, hf_vision_sd: Optional[Dict[str, torch.Tensor]] = None):
        """Load an HF ``vision_model`` state dict (prefix optional); ``None`` restores pre-trained."""
        vm = self.classifier.clip_model.vision_model
        if hf_vision_sd is None:
            vm.load_state_dict(self.base_vision)
            return
        sd = {k[len("vision_model."):] if k.startswith("vision_model.") else k: v
              for k, v in hf_vision_sd.items()}
        missing, unexpected = vm.load_state_dict(sd, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing), (missing, unexpected)

    @torch.no_grad()
    def evaluate(self, task) -> float:
        """Top-1 accuracy on ``task`` (fraction in [0, 1])."""
        self.classifier.zeroshot_weights = self._head(task)
        correct = n = 0
        for x, y in self._batches(task):
            pred = self.classifier(x.to(self.device, non_blocking=True)).argmax(dim=-1).cpu()
            correct += (pred == y).sum().item()
            n += y.numel()
        return correct / n
