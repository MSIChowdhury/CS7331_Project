"""
benchmark.py — Full Benchmark Runner
=====================================
Runs the complete evaluation pipeline:
  1. Load KITTI frames (or synthetic clouds)
  2. Extract geometric fingerprint
  3. Select kernel config via bandit (or fixed config for baselines)
  4. Run voxel ICP kernel
  5. Measure latency + energy
  6. Compute RTE/RRE against ground truth
  7. Log results to results/csvs/

Usage (inside Docker):
    python /workspace/src/evaluation/benchmark.py \\
        --config /workspace/configs/experiment_config.yaml \\
        --bandit-state /workspace/experiments/phase_c_bandit/checkpoints/final.npz \\
        --output-dir /workspace/results \\
        --mode bandit  # or: baseline_pcl, baseline_optuna, baseline_vanicp
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """One row in the benchmark CSV."""
    method: str
    sequence: int
    frame_idx: int
    n_points: int
    latency_ms: float
    energy_mj: float          # 0.0 on RTX 5080
    rte_m: float
    rre_deg: float
    converged: bool
    action_idx: int           # -1 for baselines
    cluster_size: int
    block_dim_x: int
    precision: int
    voxel_size_m: float
    fingerprint_latency_ms: float
    bandit_select_latency_ms: float


class BenchmarkRunner:
    """
    Orchestrates full benchmark evaluation.

    Phase D: run with trained bandit + all baselines.
    Phase A/B/C: run individual methods for debugging.
    """

    def __init__(
        self,
        config_path: Path,
        output_dir: Path,
        mode: str = "bandit",
        bandit_state_path: Optional[Path] = None,
        n_frames: Optional[int] = None,
    ) -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.n_frames = n_frames

        self._setup_components(bandit_state_path)

    def _setup_components(self, bandit_state_path: Optional[Path]) -> None:
        from src.evaluation.kitti_loader import KITTILoader
        from src.autotuner.fingerprint_cpu import FingerprintExtractor, FingerprintConfig
        from src.autotuner.search_space import SearchSpace
        from src.profiling.nvml_logger import NVMLEnergyLogger

        self.loader = KITTILoader(
            kitti_root=Path(self.cfg["dataset"]["kitti_root"])
        )
        self.fingerprinter = FingerprintExtractor()
        self.search_space  = SearchSpace(
            yaml_path=Path("configs/search_space.yaml")
        )

        if self.mode == "bandit" and bandit_state_path:
            from src.autotuner.bandit import LinUCBBandit, BanditConfig
            bcfg = BanditConfig(n_actions=self.search_space.n_actions)
            self.bandit = LinUCBBandit(bcfg, self.search_space.actions)
            self.bandit.load(bandit_state_path)
            logger.info("Bandit loaded from %s", bandit_state_path)
        else:
            self.bandit = None

        self.energy_logger = NVMLEnergyLogger(device_idx=0)

    def run(self, sequences: list[int]) -> list[BenchmarkResult]:
        results = []
        csv_path = self.output_dir / f"benchmark_{self.mode}_{int(time.time())}.csv"

        with self.energy_logger:
            baseline_mw = self.energy_logger.measure_idle_power(duration_s=5.0)
            logger.info("Idle baseline: %.1f mW", baseline_mw)

            with open(csv_path, "w", newline="") as csvf:
                writer = None

                for seq in sequences:
                    logger.info("Running sequence %02d...", seq)
                    n = 0
                    for src_frame, tgt_frame in self.loader.iter_consecutive_pairs(seq):
                        result = self._run_one_pair(src_frame, tgt_frame, baseline_mw)
                        results.append(result)

                        if writer is None:
                            writer = csv.DictWriter(csvf, fieldnames=asdict(result).keys())
                            writer.writeheader()
                        writer.writerow(asdict(result))
                        csvf.flush()

                        n += 1
                        if self.n_frames and n >= self.n_frames:
                            break

        logger.info("Results saved to %s (%d rows)", csv_path, len(results))
        return results

    def _run_one_pair(self, src_frame, tgt_frame, baseline_mw: float) -> BenchmarkResult:
        from src.autotuner.reward import ExecutionObservation

        # ── Fingerprint ───────────────────────────────────────
        fp_result = self.fingerprinter.extract(src_frame.xyz)

        # ── Bandit / config selection ─────────────────────────
        t_select = time.perf_counter()
        if self.bandit is not None:
            action_idx = self.bandit.select(fp_result.features.astype(np.float64))
            config = self.search_space.action_at(action_idx)
        else:
            # Baseline: use default config (Phase B best static, or hardcoded)
            action_idx = -1
            config = self.search_space.actions[0]  # placeholder
        select_ms = (time.perf_counter() - t_select) * 1000.0

        # ── Kernel execution (placeholder until Phase B CUDA build) ──
        latency_ms = 0.0
        energy_mj  = 0.0
        rte_m      = float("nan")
        rre_deg    = float("nan")
        converged  = False

        # TODO(Phase B): call runVoxelICP via ctypes or Python CUDA binding
        # result, timing = run_voxel_icp(src_frame.xyz, tgt_frame.xyz, config, energy_logger)

        return BenchmarkResult(
            method=self.mode,
            sequence=src_frame.sequence,
            frame_idx=src_frame.frame_idx,
            n_points=src_frame.n_points,
            latency_ms=latency_ms,
            energy_mj=energy_mj,
            rte_m=rte_m,
            rre_deg=rre_deg,
            converged=converged,
            action_idx=action_idx,
            cluster_size=config.cluster_size,
            block_dim_x=config.block_dim_x,
            precision=config.precision,
            voxel_size_m=config.voxel_size,
            fingerprint_latency_ms=fp_result.latency_ms,
            bandit_select_latency_ms=select_ms,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="PCR-Bandit benchmark runner")
    parser.add_argument("--config",       type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--bandit-state", type=Path, default=None)
    parser.add_argument("--output-dir",   type=Path, default=Path("results"))
    parser.add_argument("--mode",         type=str,  default="bandit",
                        choices=["bandit", "baseline_pcl", "baseline_optuna", "baseline_vanicp"])
    parser.add_argument("--sequences",    type=int,  nargs="+", default=[7, 8, 9, 10])
    parser.add_argument("--n-frames",     type=int,  default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    runner = BenchmarkRunner(
        config_path=args.config,
        output_dir=args.output_dir,
        mode=args.mode,
        bandit_state_path=args.bandit_state,
        n_frames=args.n_frames,
    )
    results = runner.run(args.sequences)
    logger.info("Benchmark complete: %d frames", len(results))


if __name__ == "__main__":
    main()
