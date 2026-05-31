"""Random kernel-configuration baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RandomPolicy:
    n_actions: int
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def select(self, _context: np.ndarray | None = None) -> int:
        return int(self._rng.integers(0, self.n_actions))

    def update(self, *_args, **_kwargs) -> None:
        return None
