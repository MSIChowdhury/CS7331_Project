"""
arch_transfer.py — Architecture Transfer Study (Phase D)
=========================================================
Studies zero-shot and few-shot transfer of the LinUCB policy
trained on LEAP2 A100 (sm_80) to RTX 5080 (sm_100).

Transfer scenarios:
  1. Zero-shot: A100-trained policy run directly on RTX 5080
     - Measures Pareto gap vs. oracle (policy trained on RTX 5080)
  2. Fine-tuned: 50-episode fine-tune on RTX 5080 starting from A100 policy
     - Measures recovery time and final gap vs. oracle

Why transfer is interesting:
  - In deployment, robot may have different GPU than training platform
  - LinUCB context (fingerprint) is hardware-agnostic (geometric features)
  - But optimal kernel config IS hardware-dependent (different peak configs)
  - Transfer study quantifies how much re-training is needed

Expected outcome:
  - FP16 configs likely transfer well (safe on all targets)
  - FP4 configs (sm_100 only) may be selected more after fine-tuning
  - Cluster size preferences may shift (A100 cluster=1, RTX5080 cluster=4/8)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class TransferConfig:
    """Configuration for the architecture transfer study."""
    source_policy_path: Path       # A100-trained bandit state (.npz)
    target_platform: str           # "rtx5080" or "a100"
    n_finetuning_episodes: int = 50
    kitti_sequences: list[int] = None   # sequences to use for fine-tuning

    def __post_init__(self):
        if self.kitti_sequences is None:
            # Use first 2 training sequences for fine-tuning (minimal data)
            self.kitti_sequences = [0, 1]


@dataclass
class TransferResult:
    """Summary of a transfer experiment."""
    scenario: str           # "zero_shot" or "finetuned_50ep"
    source_platform: str    # "a100"
    target_platform: str    # "rtx5080"
    pareto_gap_pct: float   # % worse than oracle (oracle = trained on target)
    best_latency_ms: float
    best_energy_mj: float
    n_finetuning_steps: int


class ArchitectureTransfer:
    """
    Manages the architecture transfer experiment.

    Phase D workflow:
    1. Load A100-trained policy
    2. Run zero-shot on RTX 5080 eval sequences
    3. Fine-tune on 50 episodes from RTX 5080
    4. Re-evaluate and compute Pareto gap vs. oracle
    """

    def __init__(self, cfg: TransferConfig) -> None:
        self.cfg = cfg
        self._load_policy()

    def _load_policy(self) -> None:
        from src.autotuner.bandit import LinUCBBandit, BanditConfig
        from src.autotuner.search_space import SearchSpace

        self.search_space = SearchSpace(yaml_path=Path("configs/search_space.yaml"))
        bcfg = BanditConfig(n_actions=self.search_space.n_actions)
        self.bandit = LinUCBBandit(bcfg, self.search_space.actions)
        self.bandit.load(self.cfg.source_policy_path)
        logger.info("Policy loaded from %s (steps=%d)",
                    self.cfg.source_policy_path, self.bandit.state.total_steps)

    def zero_shot_eval(self, sequences: list[int]) -> dict:
        """
        Evaluate A100 policy on RTX 5080 without any fine-tuning.
        Returns per-frame latency and energy measurements.
        """
        logger.info("Zero-shot transfer: A100 → %s, sequences=%s",
                    self.cfg.target_platform, sequences)
        # TODO(Phase D): run full benchmark with self.bandit (frozen, no updates)
        # Call benchmark.py with mode=bandit but disable bandit.update()
        results = {
            "scenario": "zero_shot",
            "source": "a100",
            "target": self.cfg.target_platform,
            "latencies_ms": [],
            "energies_mj": [],
        }
        return results

    def finetune(self, n_episodes: int = 50) -> None:
        """
        Fine-tune the policy on the target platform for N episodes.
        Each episode = one KITTI frame pair + bandit update.
        """
        logger.info("Fine-tuning: %d episodes on %s", n_episodes, self.cfg.target_platform)
        # TODO(Phase D): run bandit in online mode on RTX 5080
        # with reward from actual kernel measurements
        # self.bandit.update(action, context, reward) for each step

    def finetune_and_eval(self, eval_sequences: list[int]) -> TransferResult:
        """Run fine-tuning then evaluation. Full transfer study."""
        self.finetune(self.cfg.n_finetuning_episodes)
        eval_results = self.zero_shot_eval(eval_sequences)

        # Placeholder — Phase D fills with real Pareto gap computation
        return TransferResult(
            scenario=f"finetuned_{self.cfg.n_finetuning_episodes}ep",
            source_platform="a100",
            target_platform=self.cfg.target_platform,
            pareto_gap_pct=float("nan"),  # computed vs. oracle in Phase D
            best_latency_ms=float("nan"),
            best_energy_mj=float("nan"),
            n_finetuning_steps=self.cfg.n_finetuning_episodes,
        )

    def run_full_study(self, eval_sequences: list[int]) -> list[TransferResult]:
        """Run both zero-shot and fine-tuned scenarios."""
        results = []

        # Zero-shot
        zs_raw = self.zero_shot_eval(eval_sequences)
        results.append(TransferResult(
            scenario="zero_shot",
            source_platform="a100",
            target_platform=self.cfg.target_platform,
            pareto_gap_pct=float("nan"),
            best_latency_ms=float("nan"),
            best_energy_mj=float("nan"),
            n_finetuning_steps=0,
        ))

        # Fine-tuned
        ft_result = self.finetune_and_eval(eval_sequences)
        results.append(ft_result)

        return results
