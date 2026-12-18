"""Continual EMR-Merging (C.EMR).

A one-pass continual extension of EMR-Merging used as a Merging-then-Reconstruction
baseline in the SST paper. It keeps no fine-tuned checkpoints; per tracked
parameter it maintains a sign-elected unified vector together with a per-task
binary mask and rescaler, all frozen at arrival time (strict continual learning:
no retroactive edits).

For an arriving task vector ``Δ`` (per key ``n``):

* update the Welford running mean ``μ_n`` of all arrived task vectors;
* elect signs from the running mean: ``flag_n = sign(μ_n)``;
* this task's mask keeps entries whose sign agrees: ``mask = (Δ_n · flag_n) > 0``;
* accumulate the unified magnitude elementwise:
  ``unified_n = max(|unified_n|, |mask · Δ_n|) · flag_n``;
* freeze a rescaler ``= Σ_n mean|Δ_n| / Σ_n mean|mask · Δ_n|``.

The reconstructed vector for task ``t`` is ``unified · mask_t · rescaler_t``.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from .base import ContinualMerger


class ContinualEMR(ContinualMerger):
    """Continual EMR-Merging merger."""

    def __init__(self) -> None:
        super().__init__()
        self.unified_vector: Dict[str, torch.Tensor] = {}
        self.running_mean: Dict[str, torch.Tensor] = {}      # Welford online mean
        self.masks: Dict[str, List[torch.Tensor]] = {}       # per-task boolean masks
        self.rescalers: List[float] = []                     # per-task scalar

    def add_task(self, task_vector, **kwargs) -> None:
        tv = task_vector.vector

        # Welford update of the running mean (uses the post-increment count).
        n_new = self.task_count + 1
        for n, param in tv.items():
            if n not in self.running_mean:
                self.running_mean[n] = param.clone().float()
            else:
                self.running_mean[n] += (param.float() - self.running_mean[n]) / n_new

        scale = masked_scale = 0.0
        for n, param in tv.items():
            flag = (self.running_mean[n] > 0).float() * 2 - 1
            mask = (param * flag) > 0
            param_abs = torch.abs(mask.float() * param)
            scale += torch.mean(torch.abs(param)).item()
            masked_scale += torch.mean(param_abs).item()

            if n not in self.unified_vector:
                self.unified_vector[n] = param_abs * flag
            else:
                old_abs = torch.abs(self.unified_vector[n])
                self.unified_vector[n] = torch.where(param_abs > old_abs, param_abs, old_abs) * flag

            self.masks.setdefault(n, []).append(mask)

        self.rescalers.append(scale / max(masked_scale, 1e-8))
        self.task_count += 1

    def get_task_vector(self, task_idx: int) -> Dict[str, torch.Tensor]:
        assert 0 <= task_idx < self.task_count
        r = self.rescalers[task_idx]
        return {
            n: self.unified_vector[n] * self.masks[n][task_idx].float() * r
            for n in self.unified_vector
        }
