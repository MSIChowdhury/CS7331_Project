"""
reward.py — Multi-Objective Reward Function
===========================================
Computes the scalar reward signal from kernel execution observations.

Reward: r = -(α_w * latency_ms + β_w * energy_mJ)

Negative because the bandit maximizes reward ↔ we minimize cost.

α_w = 1.0, β_w = 0.0 → pure latency ("Sprint" mode)
α_w = 0.0, β_w = 1.0 → pure energy ("Limp-Home" mode)
α_w = 0.5, β_w = 0.5 → balanced

Energy is ONLY reliable on LEAP2 A100 (NVML ~1ms resolution).
On RTX 5080 (NVML ~10ms resolution, kernel ~2ms), energy_mj = 0
and β_w is forced to 0.0 automatically.

Phase C: sweep α_w from 0.0 to 1.0 in 0.1 steps to trace Pareto frontier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RewardConfig:
    alpha_w: float = 0.5          # latency weight
    beta_w: float  = 0.5          # energy weight
    # Normalization constants (estimated from Phase B Optuna search results)
    # Update after Phase B with actual observed ranges
    latency_norm_ms: float  = 10.0    # typical max latency (ms)
    energy_norm_mj: float   = 50.0    # typical max energy (mJ, A100 only)
    # Safety: clip extreme values before normalization
    max_latency_ms: float   = 100.0   # cap at 100ms (kernel timeout)
    max_energy_mj: float    = 500.0   # cap at 500mJ
    # Whether energy measurement is reliable on this platform
    energy_reliable: bool   = False   # set to True on LEAP2 A100


@dataclass
class ExecutionObservation:
    """Raw measurement from one kernel execution."""
    latency_ms: float
    energy_mj: float          # 0.0 if platform energy is unreliable
    rte_m: float              # Relative Translation Error (registration quality)
    rre_deg: float            # Relative Rotation Error
    converged: bool
    action_idx: int
    cloud_id: str = ""


class RewardFunction:
    """
    Computes scalar reward from execution observations.

    Normalizes latency and energy to comparable scales before weighting.
    Adds a quality penalty for non-convergence.
    """

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.cfg = config or RewardConfig()
        if not self.cfg.energy_reliable and self.cfg.beta_w > 0.0:
            logger.warning(
                "energy_reliable=False but beta_w=%.1f > 0. "
                "Energy term will be 0. Switch to LEAP2 A100 for energy-aware training.",
                self.cfg.beta_w
            )

    def __call__(self, obs: ExecutionObservation) -> float:
        return self.compute(obs)

    def compute(self, obs: ExecutionObservation) -> float:
        """
        Compute reward for a single execution observation.

        Returns:
            float — higher is better (negative latency/energy combo)
        """
        # Clip to sane ranges
        lat = min(obs.latency_ms, self.cfg.max_latency_ms)
        eng = min(obs.energy_mj, self.cfg.max_energy_mj)

        # If platform energy is unreliable, force energy term to 0
        if not self.cfg.energy_reliable:
            eng = 0.0

        # Normalize to [0, 1] range (approximate)
        lat_norm = lat / self.cfg.latency_norm_ms
        eng_norm = eng / (self.cfg.energy_norm_mj + 1e-6)

        # Primary reward: weighted sum (negated to maximize)
        reward = -(self.cfg.alpha_w * lat_norm + self.cfg.beta_w * eng_norm)

        # Quality penalty: non-convergence is bad
        # Phase D will tune this penalty; for now, a fixed 10% penalty
        if not obs.converged:
            reward -= 0.1

        return float(reward)

    def compute_normalized_cost(self, latency_ms: float, energy_mj: float) -> float:
        """
        Compute the normalized cost (for Pareto frontier computation).
        Returns raw (latency_norm, energy_norm) for Pareto plots.
        """
        lat_norm = min(latency_ms, self.cfg.max_latency_ms) / self.cfg.latency_norm_ms
        eng_norm = min(energy_mj,  self.cfg.max_energy_mj)  / (self.cfg.energy_norm_mj + 1e-6)
        return lat_norm, eng_norm

    @staticmethod
    def sweep_weights(
        observations: list[ExecutionObservation],
        n_steps: int = 11,
    ) -> list[dict]:
        """
        Sweep α_w from 0.0 to 1.0 to trace Pareto frontier.

        For each weight setting, find which action is "optimal" in the
        observed data. Used in Phase C for Pareto analysis.

        Args:
            observations: list of ExecutionObservation from bandit training
            n_steps:      number of α_w values (default 11: 0.0, 0.1, ..., 1.0)

        Returns:
            list of dicts: {alpha_w, beta_w, best_action, best_latency, best_energy}
        """
        results = []
        for step in range(n_steps):
            alpha_w = step / (n_steps - 1)
            beta_w  = 1.0 - alpha_w

            cfg = RewardConfig(alpha_w=alpha_w, beta_w=beta_w, energy_reliable=True)
            rf  = RewardFunction(cfg)

            best_reward = -1e10
            best_obs    = None
            for obs in observations:
                r = rf.compute(obs)
                if r > best_reward:
                    best_reward = r
                    best_obs    = obs

            if best_obs is not None:
                results.append({
                    "alpha_w":      alpha_w,
                    "beta_w":       beta_w,
                    "best_action":  best_obs.action_idx,
                    "best_latency_ms": best_obs.latency_ms,
                    "best_energy_mj":  best_obs.energy_mj,
                    "best_reward":  best_reward,
                })

        return results
