"""Epsilon-greedy baseline for the 108-action kernel space."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EpsilonGreedyPolicy:
    n_actions: int
    epsilon: float = 0.1
    seed: int = 42
    counts: np.ndarray = field(init=False)
    value_sums: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)
        self.value_sums = np.zeros(self.n_actions, dtype=np.float64)

    def select(self, _context: np.ndarray | None = None) -> int:
        if self._rng.random() < self.epsilon or not np.any(self.counts):
            return int(self._rng.integers(0, self.n_actions))
        means = np.divide(
            self.value_sums,
            np.maximum(self.counts, 1),
            out=np.full(self.n_actions, -np.inf, dtype=np.float64),
            where=self.counts > 0,
        )
        return int(np.argmax(means))

    def update(self, action: int, _context: np.ndarray, observed_latency_ms: float) -> None:
        self.counts[action] += 1
        self.value_sums[action] += -float(observed_latency_ms)
