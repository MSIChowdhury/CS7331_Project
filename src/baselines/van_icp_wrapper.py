"""VAN-ICP baseline wrapper.

The wrapper records a comparable result schema whether the external VAN-ICP
implementation is available or the code falls back to Open3D ICP.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VanICPResult:
    method: str
    dataset: str
    sequence: int
    n_points: int
    config_id: int
    observed_latency_ms: float
    measured_energy_mj: float
    rte_m: float
    rre_deg: float
    converged: bool
    backend: str


class VanICPWrapper:
    def __init__(self) -> None:
        self.backend = self._detect_backend()
        logger.info("We observe VAN-ICP backend=%s", self.backend)

    @staticmethod
    def _detect_backend() -> str:
        try:
            import vanicp  # noqa: F401

            return "vanicp"
        except ImportError:
            pass
        try:
            import open3d  # noqa: F401

            return "open3d_cpu"
        except ImportError:
            return "none"

    def register(self, source_xyz: np.ndarray, target_xyz: np.ndarray, voxel_size: float = 0.1, max_iters: int = 50) -> VanICPResult:
        start = time.perf_counter()
        converged = False
        if self.backend == "open3d_cpu":
            converged = self._run_open3d(source_xyz, target_xyz, voxel_size, max_iters)
        elif self.backend == "vanicp":
            raise NotImplementedError("Connect external VAN-ICP source before Phase D.")
        observed_latency_ms = (time.perf_counter() - start) * 1000.0
        return VanICPResult(
            method="VAN-ICP",
            dataset="kitti",
            sequence=-1,
            n_points=int(len(source_xyz)),
            config_id=-1,
            observed_latency_ms=observed_latency_ms,
            measured_energy_mj=0.0,
            rte_m=float("nan"),
            rre_deg=float("nan"),
            converged=converged,
            backend=self.backend,
        )

    def _run_open3d(self, source_xyz: np.ndarray, target_xyz: np.ndarray, voxel_size: float, max_iters: int) -> bool:
        import open3d as o3d

        src = o3d.geometry.PointCloud()
        tgt = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(source_xyz.astype(np.float64))
        tgt.points = o3d.utility.Vector3dVector(target_xyz.astype(np.float64))
        result = o3d.pipelines.registration.registration_icp(
            src.voxel_down_sample(voxel_size),
            tgt.voxel_down_sample(voxel_size),
            max_correspondence_distance=voxel_size * 5.0,
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iters),
        )
        return bool(result.fitness > 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="VAN-ICP baseline wrapper scaffold.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/csvs"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    VanICPWrapper()


if __name__ == "__main__":
    main()
