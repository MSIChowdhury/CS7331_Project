"""
optuna_static.py — Bayesian Static Autotuner Baseline (Phase B)
================================================================
Runs a 200-trial Optuna study over the kernel search space to find
the single best static configuration for each GPU (RTX 5080, A100).

This is Baseline 2 in the paper:
  - Static Optuna: best fixed config found offline via Bayesian search
  - Compared against PCR-Bandit's online, geometry-adaptive policy

Key differentiation from PCR-Bandit:
  - Optuna is offline (runs once, produces one config for all geometries)
  - PCR-Bandit is online (adapts per-cloud, geometry-aware)
  - For heterogeneous KITTI (mix of sparse/dense scenes), the static
    config will be suboptimal on at least half the clouds

Usage (inside Docker, Phase B):
    python src/baselines/optuna_static.py \\
        --config configs/experiment_config.yaml \\
        --output-dir results \\
        --n-trials 200 \\
        --objective latency   # or: energy (A100 only), combined
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class OptunaConfig:
    n_trials: int = 200
    objective: str = "latency"   # "latency", "energy", "combined"
    sampler: str = "TPE"
    seed: int = 42


class OptunaTuner:
    """
    Runs Optuna over the kernel search space.
    Used in Phase B to map the performance landscape and generate
    the static baseline config for Phase D comparison.
    """

    def __init__(
        self,
        config: OptunaConfig,
        exp_cfg: dict,
        output_dir: Path,
    ) -> None:
        self.cfg = config
        self.exp_cfg = exp_cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_config = None

    def run(self) -> dict:
        """
        Run Optuna study and return best found config.

        Returns:
            dict with best config params and achieved objective value
        """
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.error("optuna not installed — run inside Docker container")
            raise

        sampler = optuna.samplers.TPESampler(seed=self.cfg.seed)
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=f"pcr_bandit_phase_b_{self.cfg.objective}",
            storage=self.exp_cfg.get("optuna", {}).get("storage"),
            load_if_exists=True,
        )

        study.optimize(self._objective, n_trials=self.cfg.n_trials)

        best = study.best_params
        best_val = study.best_value

        logger.info("Optuna complete: best %s=%.3f with config=%s",
                    self.cfg.objective, best_val, best)

        # Save best config
        import json
        out_path = self.output_dir / f"optuna_best_config_{self.cfg.objective}.json"
        with open(out_path, "w") as f:
            json.dump({"best_params": best, "best_value": best_val}, f, indent=2)
        logger.info("Best config saved to %s", out_path)

        # Save all trials as CSV
        df = study.trials_dataframe()
        csv_path = self.output_dir / f"optuna_trials_{self.cfg.objective}.csv"
        df.to_csv(csv_path, index=False)
        logger.info("All trials saved to %s", csv_path)

        return {"best_params": best, "best_value": best_val}

    def _objective(self, trial) -> float:
        """
        Optuna objective: run ICP kernel with trial config, return cost.
        """
        # Sample parameters from search space
        cluster_size    = trial.suggest_categorical("cluster_size",    [1, 2, 4, 8])
        block_dim_x     = trial.suggest_categorical("block_dim_x",     [128, 256])
        voxel_tile_log2 = trial.suggest_categorical("voxel_tile_log2", [2, 3, 4])
        precision       = trial.suggest_categorical("precision",       [0, 1, 2])
        voxel_size_cm   = trial.suggest_categorical("voxel_size_cm",   [10, 25, 50])
        max_iters       = trial.suggest_categorical("max_iters",       [20, 50])

        # TODO(Phase B): run actual kernel measurement
        # result = run_voxel_icp(kitti_frame, KernelConfig(...))
        # Return latency_ms (or energy_mj or combined)

        # Placeholder: random objective (Phase B replaces this)
        import random
        random.seed(trial.number)
        latency_ms = random.uniform(1.0, 20.0)
        energy_mj  = random.uniform(5.0, 100.0)

        if self.cfg.objective == "latency":
            return latency_ms
        elif self.cfg.objective == "energy":
            return energy_mj
        else:  # combined
            return 0.5 * latency_ms / 10.0 + 0.5 * energy_mj / 50.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna static autotuner (Phase B baseline)")
    parser.add_argument("--config",     type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/phase_b_optuna"))
    parser.add_argument("--n-trials",   type=int,  default=200)
    parser.add_argument("--objective",  type=str,  default="latency",
                        choices=["latency", "energy", "combined"])
    parser.add_argument("--seed",       type=int,  default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    with open(args.config) as f:
        exp_cfg = yaml.safe_load(f)

    tuner = OptunaTuner(
        config=OptunaConfig(n_trials=args.n_trials, objective=args.objective, seed=args.seed),
        exp_cfg=exp_cfg,
        output_dir=args.output_dir,
    )
    tuner.run()


if __name__ == "__main__":
    main()
