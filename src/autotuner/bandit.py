"""
bandit.py — LinUCB Contextual Bandit for Kernel Autotuning
==========================================================
Implements the LinUCB algorithm (Li et al., 2010) for selecting
CUDA kernel configurations based on a geometric fingerprint context.

Algorithm:
  For each incoming point cloud:
  1. Extract fingerprint x ∈ ℝ^d  (d=8)
  2. Select: a* = argmax_a (θ_a^T x + α * sqrt(x^T A_a^{-1} x))
  3. Execute kernel with config a*
  4. Observe reward r = -(α_w * latency_ms + β_w * energy_mJ)
  5. Update: A_a += x x^T,  b_a += r * x

Per-action state: O(d²) storage, O(d²) update → runs in microseconds.
Formal guarantee: O(d * sqrt(T * log(T))) cumulative regret.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

FINGERPRINT_DIM = 8


@dataclass
class BanditConfig:
    """LinUCB hyperparameters — tuned from configs/bandit_config.yaml."""
    alpha: float = 1.0          # exploration coefficient
    d: int = FINGERPRINT_DIM    # context dimension
    n_actions: int = 0          # set at init from SearchSpace
    reward_alpha_w: float = 0.5  # latency weight in reward
    reward_beta_w: float = 0.5   # energy weight in reward (alpha_w + beta_w = 1 implied)
    delta: float = 1e-3          # regularization (A_a = delta * I initially)


@dataclass
class BanditState:
    """Serializable state for checkpoint / export."""
    A: np.ndarray    # (n_actions, d, d) — feature covariance per action
    b: np.ndarray    # (n_actions, d)    — reward-weighted features per action
    counts: np.ndarray  # (n_actions,) — pull counts
    total_steps: int = 0


class LinUCBBandit:
    """
    Disjoint LinUCB bandit.

    Each action (kernel config) has its own independent linear model.
    This is the "disjoint" variant — simpler and more interpretable
    than the hybrid variant for our discrete config space.
    """

    def __init__(
        self,
        config: BanditConfig,
        action_configs: list,  # list of KernelConfig-like objects from SearchSpace
    ) -> None:
        self.cfg = config
        self.action_configs = action_configs
        n = len(action_configs)
        d = config.d

        self.state = BanditState(
            A=np.stack([config.delta * np.eye(d) for _ in range(n)]),  # (n, d, d)
            b=np.zeros((n, d), dtype=np.float64),
            counts=np.zeros(n, dtype=np.int64),
        )
        # Cache A_inv to avoid per-step matrix inversion
        self._A_inv = np.stack([np.eye(d) / config.delta for _ in range(n)])
        self._dirty = np.zeros(n, dtype=bool)  # which A_inv need recompute

        logger.info("LinUCBBandit: %d actions, d=%d, alpha=%.2f", n, d, config.alpha)

    # ── Core algorithm ──────────────────────────────────────────
    def select(self, context: np.ndarray) -> int:
        """
        Select action given context vector.

        Args:
            context: float64 array of shape (d,) — normalized fingerprint

        Returns:
            action index (int)
        """
        t0 = time.perf_counter()
        assert context.shape == (self.cfg.d,), f"Expected ({self.cfg.d},), got {context.shape}"

        x = context.astype(np.float64)
        n = len(self.action_configs)

        # Recompute dirty A_inv entries
        for a in np.where(self._dirty)[0]:
            self._A_inv[a] = np.linalg.inv(self.state.A[a])
            self._dirty[a] = False

        # UCB score for each action: θ^T x + α * sqrt(x^T A^{-1} x)
        scores = np.empty(n)
        for a in range(n):
            theta_a = self._A_inv[a] @ self.state.b[a]         # (d,)
            exploit  = theta_a @ x                               # scalar
            explore  = self.cfg.alpha * np.sqrt(x @ self._A_inv[a] @ x)  # scalar
            scores[a] = exploit + explore

        action = int(np.argmax(scores))

        overhead_ms = (time.perf_counter() - t0) * 1000.0
        if overhead_ms > 0.1:  # warn if selection > 0.1ms (budget = 0.5ms total w/ fingerprint)
            logger.warning("LinUCB select overhead %.3fms (action=%d)", overhead_ms, action)

        return action

    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        """
        Update model after observing reward.

        Args:
            action:  index of chosen action
            context: same context passed to select()
            reward:  scalar reward (higher = better; typically negative latency/energy combo)
        """
        x = context.astype(np.float64)
        self.state.A[action] += np.outer(x, x)
        self.state.b[action] += reward * x
        self.state.counts[action] += 1
        self.state.total_steps += 1
        self._dirty[action] = True

    # ── Reward computation ──────────────────────────────────────
    def compute_reward(self, latency_ms: float, energy_mj: float) -> float:
        """
        Multi-objective reward: r = -(α_w * latency_ms + β_w * energy_mJ)

        Higher reward = lower combined cost. Signs chosen so the bandit
        maximizes reward ↔ minimizes latency+energy tradeoff.
        """
        return -(self.cfg.reward_alpha_w * latency_ms +
                 self.cfg.reward_beta_w  * energy_mj)

    # ── Checkpoint / Export ─────────────────────────────────────
    def save(self, path: Path) -> None:
        """Save bandit state to disk (NumPy npz format)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            A=self.state.A,
            b=self.state.b,
            counts=self.state.counts,
            total_steps=np.array([self.state.total_steps]),
        )
        logger.info("Bandit state saved to %s (steps=%d)", path, self.state.total_steps)

    def load(self, path: Path) -> None:
        """Restore bandit state from disk."""
        data = np.load(path)
        self.state.A = data["A"]
        self.state.b = data["b"]
        self.state.counts = data["counts"]
        self.state.total_steps = int(data["total_steps"][0])
        # Reset A_inv cache
        n = len(self.action_configs)
        self._A_inv = np.stack([np.linalg.inv(self.state.A[a]) for a in range(n)])
        self._dirty[:] = False
        logger.info("Bandit state loaded from %s (steps=%d)", path, self.state.total_steps)

    def export_policy_header(self, path: Path) -> None:
        """
        Export policy as a C++ header (simple lookup table for inference).
        LinUCB is just θ^T x per action — no ONNX needed.
        """
        path = Path(path)
        n = len(self.action_configs)
        d = self.cfg.d

        # Pre-compute theta vectors
        thetas = np.stack([
            np.linalg.inv(self.state.A[a]) @ self.state.b[a]
            for a in range(n)
        ])  # (n, d)

        lines = [
            "// AUTO-GENERATED by bandit.py — DO NOT EDIT",
            "// PCR-Bandit LinUCB policy (disjoint, d=%d, n_actions=%d)" % (d, n),
            "#pragma once",
            "#include <array>",
            "",
            "namespace pcr_bandit {",
            "",
            "constexpr int FINGERPRINT_DIM = %d;" % d,
            "constexpr int N_ACTIONS       = %d;" % n,
            "",
            "// θ_a vectors: policy[a][i] = θ_{a,i}",
            "constexpr std::array<std::array<double, FINGERPRINT_DIM>, N_ACTIONS> POLICY_THETA = {{",
        ]
        for a in range(n):
            vals = ", ".join(f"{v:.8f}" for v in thetas[a])
            lines.append(f"    {{{{ {vals} }}}},")
        lines += [
            "}};",
            "",
            "// Select action: argmax_a theta_a^T x",
            "inline int selectAction(const double* x) {",
            "    double best_score = -1e30;",
            "    int best_a = 0;",
            "    for (int a = 0; a < N_ACTIONS; ++a) {",
            "        double score = 0.0;",
            "        for (int i = 0; i < FINGERPRINT_DIM; ++i)",
            "            score += POLICY_THETA[a][i] * x[i];",
            "        if (score > best_score) { best_score = score; best_a = a; }",
            "    }",
            "    return best_a;",
            "}",
            "",
            "} // namespace pcr_bandit",
        ]

        path.write_text("\n".join(lines) + "\n")
        logger.info("Policy header exported to %s", path)

    # ── Diagnostics ─────────────────────────────────────────────
    def action_stats(self) -> dict:
        """Return per-action pull counts and estimated θ norms for diagnostics."""
        n = len(self.action_configs)
        thetas = np.stack([
            np.linalg.inv(self.state.A[a]) @ self.state.b[a]
            for a in range(n)
        ])
        return {
            "total_steps": self.state.total_steps,
            "pull_counts": self.state.counts.tolist(),
            "theta_norms": np.linalg.norm(thetas, axis=1).tolist(),
        }
