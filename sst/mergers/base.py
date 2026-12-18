"""Continual merger interface.

A *continual merger* consumes task vectors one at a time (streaming) and never
stores the original fine-tuned checkpoints. At any point it can reconstruct a
per-task model from the compact state it maintains.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import torch


class ContinualMerger(ABC):
    """Base class for streaming model mergers.

    Subclasses maintain a bounded set of sufficient statistics that is updated
    online by :meth:`add_task` and queried by :meth:`get_task_vector`.
    """

    def __init__(self) -> None:
        self.task_count: int = 0

    @abstractmethod
    def add_task(self, task_vector, **kwargs) -> None:
        """Incorporate one newly arrived task vector into the running state."""

    @abstractmethod
    def get_task_vector(self, task_idx: int) -> Dict[str, torch.Tensor]:
        """Reconstruct the merged task vector specialized for ``task_idx``."""

    @property
    def produces_per_task_vectors(self) -> bool:
        """Whether the merger reconstructs a distinct vector per task."""
        return True

    @property
    def default_alpha(self) -> float:
        """Scaling applied to the reconstructed task vector at evaluation time."""
        return 1.0
