"""Continual TALL Mask (C.TALL).

A one-pass continual extension of TALL-Mask used as a Merging-then-Reconstruction
baseline in the SST paper. It maintains the cumulative task vector ``S`` and, for
each arriving task, a boolean mask frozen at arrival time (never updated).

With the pre-trained weights ``θ_0`` fixed and the current multi-task vector
``S`` (sum of arrived task vectors), the mask for a task whose fine-tuned expert
is ``θ_t`` keeps the entries::

    mask_t = | θ_0 - θ_t | > λ · | (θ_0 + S) - θ_t |

Equivalently, per key, ``θ_0 - θ_t = -Δ_t`` and ``(θ_0 + S) - θ_t = S - Δ_t``.
The reconstructed vector for task ``t`` is ``S ⊙ mask_t``. Default ``λ = 0.4``.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from .base import ContinualMerger


class ContinualTALL(ContinualMerger):
    """Continual TALL-Mask merger.

    Args:
        ptm: pre-trained (zero-shot) state dict ``θ_0``.
        tall_mask_lambda: threshold ``λ`` in the mask criterion.
    """

    def __init__(self, ptm: Dict[str, torch.Tensor], tall_mask_lambda: float = 0.4) -> None:
        super().__init__()
        self.ptm = ptm
        self.tall_mask_lambda = float(tall_mask_lambda)
        self.running_sum: Dict[str, torch.Tensor] = {}       # S (per key)
        self._masks: Dict[str, List[torch.Tensor]] = {}      # per-task boolean masks

    def add_task(self, task_vector, ft_check=None, **kwargs) -> None:
        lam = self.tall_mask_lambda
        tv = task_vector.vector
        for key, delta in tv.items():
            if key not in self.running_sum:
                self.running_sum[key] = delta.clone()
            else:
                self.running_sum[key] = self.running_sum[key] + delta

            ptm_k = self.ptm[key].to(delta.device)
            ft_k = ft_check[key].to(delta.device) if ft_check is not None else ptm_k + delta
            multi_k = ptm_k + self.running_sum[key]
            mask = (ptm_k - ft_k).abs() > lam * (multi_k - ft_k).abs()
            self._masks.setdefault(key, []).append(mask.bool().cpu())
        self.task_count += 1

    def get_task_vector(self, task_idx: int) -> Dict[str, torch.Tensor]:
        assert 0 <= task_idx < self.task_count
        return {
            key: self.running_sum[key] * self._masks[key][task_idx].to(self.running_sum[key].device).float()
            for key in self.running_sum
        }
