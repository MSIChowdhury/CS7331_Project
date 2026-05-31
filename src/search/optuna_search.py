"""Offline Optuna search used to characterize the 108-config landscape."""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.search.search_space import SearchSpace

logger = logging.getLogger(__name__)


@dataclass
class OptunaRunConfig:
    n_trials: int = 200
    objective: str = "latency"
    seed: int = 42


class OptunaSearch:
    """Phase B search runner.

    The current objective is a deterministic scaffold until the CUDA benchmark
    harness is connected. The output schema matches the final Phase B files.
    """

    def __init__(
        self,
        run_config: OptunaRunConfig,
        experiment_config: dict,
        search_space: SearchSpace,
        output_dir: Path,
    ) -> None:
        self.run_config = run_config
        self.experiment_config = experiment_config
        self.search_space = search_space
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict:
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError as exc:
            raise RuntimeError("Optuna must run inside the Docker image.") from exc

        opt_cfg = self.experiment_config.get("optuna", {})
        sampler = optuna.samplers.TPESampler(seed=self.run_config.seed)
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=opt_cfg.get("study_name", "blackwell_lidar_phase_b_latency"),
            storage=opt_cfg.get("storage"),
            load_if_exists=True,
        )
        study.optimize(self._objective, n_trials=self.run_config.n_trials)

        best_action = self.search_space.action_at(int(study.best_params["config_id"]))
        result = {
            "config_id": best_action.config_id,
            "best_value": float(study.best_value),
            "objective": self.run_config.objective,
            "best_config": {
                "cluster_size": best_action.cluster_size,
                "thread_block": best_action.thread_block,
                "precision": best_action.precision,
                "tile_size": best_action.tile_size,
            },
        }
        best_path = self.output_dir / f"optuna_best_config_{self.run_config.objective}.json"
        with best_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        trials_path = self.output_dir / "optuna_trials.csv"
        study.trials_dataframe().to_csv(trials_path, index=False)
        logger.info("We observe Optuna scaffold results in %s and %s", best_path, trials_path)
        return result

    def _objective(self, trial) -> float:
        config_id = trial.suggest_int("config_id", 0, self.search_space.n_actions - 1)
        config = self.search_space.action_at(config_id)
        rng = random.Random(self.run_config.seed + trial.number)

        # Deterministic placeholder with structure: smaller tile/FP16 are stable,
        # FP4 receives a synthetic point-size benefit later in Phase B.
        precision_penalty = {"fp16": 0.0, "fp8": 0.4, "fp4": 0.8}[config.precision]
        cluster_bonus = {1: 1.2, 2: 0.8, 4: 0.4, 8: 0.6}[config.cluster_size]
        block_penalty = {128: 0.8, 256: 0.2, 512: 0.5}[config.thread_block]
        tile_penalty = {16: 0.4, 32: 0.1, 64: 0.3}[config.tile_size]
        observed_latency_ms = 2.0 + precision_penalty + cluster_bonus + block_penalty + tile_penalty
        observed_latency_ms += rng.uniform(0.0, 0.05)
        return observed_latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase B Optuna search scaffold.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--search-space", type=Path, default=Path("configs/search_space.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/phase_b_characterization"))
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--objective", choices=["latency"], default="latency")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with args.config.open("r", encoding="utf-8") as fh:
        experiment_config = yaml.safe_load(fh) or {}

    OptunaSearch(
        run_config=OptunaRunConfig(n_trials=args.n_trials, objective=args.objective, seed=args.seed),
        experiment_config=experiment_config,
        search_space=SearchSpace(args.search_space),
        output_dir=args.output_dir,
    ).run()


if __name__ == "__main__":
    main()
