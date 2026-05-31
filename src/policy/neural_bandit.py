"""NeuralUCB placeholder used as an upper-bound policy baseline.

The course deliverable focuses on LinUCB. This module defines the interface so
Phase D experiments can add a neural baseline without changing the runner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NeuralUCBPolicy:
    n_actions: int
    context_dim: int = 8
    hidden_dim: int = 64

    def select(self, _context: np.ndarray) -> int:
        raise NotImplementedError("NeuralUCB is a Phase D upper-bound baseline scaffold.")

    def update(self, *_args, **_kwargs) -> None:
        raise NotImplementedError("NeuralUCB training is added after LinUCB evaluation is stable.")
