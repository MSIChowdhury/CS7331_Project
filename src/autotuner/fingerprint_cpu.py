"""
fingerprint_cpu.py — CPU-Side Geometric Fingerprint Extractor
=============================================================
Runs on the AMD Ryzen 9 9800X3D (3D V-Cache) for real-time
fingerprint extraction from incoming KITTI LiDAR scans.

The 3D V-Cache benefits this workload because:
  - Voxel occupancy computation is an irregular spatial access pattern
  - V-Cache keeps the voxel grid hot in L3 cache (96MB vs. 32MB)
  - Reduces DRAM bandwidth pressure for large point clouds

Target: < 0.5ms total for KITTI-scale clouds (~120K points)

Output: 8-dimensional float32 numpy array (same order as fingerprint.cu)
  [0] density_mean       -- mean pts/voxel (normalized)
  [1] density_std        -- coefficient of variation of density
  [2] local_entropy      -- normalized Shannon entropy
  [3] centroid_spread_x  -- x-axis normalized spread
  [4] centroid_spread_y  -- y-axis normalized spread
  [5] centroid_spread_z  -- z-axis normalized spread
  [6] cluster_ratio      -- fraction of dense voxels
  [7] bbox_volume        -- log10 bbox volume, normalized
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

FINGERPRINT_DIM = 8
DEFAULT_VOXEL_SIZE = 0.5       # meters
CLUSTER_DENSITY_THRESHOLD = 5  # pts/voxel to be "dense"


@dataclass
class FingerprintConfig:
    voxel_size: float = DEFAULT_VOXEL_SIZE
    density_threshold: float = float(CLUSTER_DENSITY_THRESHOLD)
    # Normalization ranges (estimated from KITTI dataset statistics)
    # Updated after Phase A benchmarking
    max_log_volume: float = 9.0
    log_volume_offset: float = 3.0


@dataclass
class FingerprintResult:
    features: np.ndarray          # shape (8,), float32
    latency_ms: float             # extraction time
    n_points: int
    n_occupied_voxels: int
    bbox: tuple[float, float, float, float, float, float]  # xmin,xmax,ymin,ymax,zmin,zmax


class FingerprintExtractor:
    """
    CPU-side geometric fingerprint extractor for LiDAR point clouds.

    Designed to run on the AMD Ryzen 9 9800X3D with 3D V-Cache.
    Uses pure NumPy for vectorized computation — no Python loops
    over individual points.
    """

    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        self.cfg = config or FingerprintConfig()
        logger.debug("FingerprintExtractor initialized: voxel_size=%.3fm", self.cfg.voxel_size)

    def extract(self, points: np.ndarray) -> FingerprintResult:
        """
        Extract 8-dim fingerprint from point cloud.

        Args:
            points: float32 array of shape (N, 3) — x, y, z coordinates

        Returns:
            FingerprintResult with .features as the 8-dim vector
        """
        t0 = time.perf_counter()

        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"points must be (N,3), got {points.shape}")

        pts = points[:, :3].astype(np.float32)
        n = len(pts)

        # ── Bounding box ──────────────────────────────────────
        xmin, ymin, zmin = pts.min(axis=0)
        xmax, ymax, zmax = pts.max(axis=0)

        spread = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float32)
        max_dim = float(spread.max()) + 1e-6
        bbox_vol = float(np.prod(spread)) + 1e-6

        # ── Voxel grid occupancy (vectorized) ─────────────────
        vs = self.cfg.voxel_size
        vx = int(np.ceil((xmax - xmin) / vs)) + 1
        vy = int(np.ceil((ymax - ymin) / vs)) + 1
        vz = int(np.ceil((zmax - zmin) / vs)) + 1

        ix = np.clip(((pts[:, 0] - xmin) / vs).astype(np.int32), 0, vx - 1)
        iy = np.clip(((pts[:, 1] - ymin) / vs).astype(np.int32), 0, vy - 1)
        iz = np.clip(((pts[:, 2] - zmin) / vs).astype(np.int32), 0, vz - 1)

        # Linearize voxel indices — V-Cache helps with the random access pattern
        vox_idx = iz * (vy * vx) + iy * vx + ix  # shape (N,)

        # Count points per voxel
        counts = np.bincount(vox_idx, minlength=vx * vy * vz).astype(np.float32)
        occupied = counts[counts > 0]
        n_occupied = len(occupied)

        # ── Density statistics ────────────────────────────────
        mean_den = float(occupied.mean()) if n_occupied > 0 else 0.0
        std_den  = float(occupied.std())  if n_occupied > 1 else 0.0
        cv_den   = std_den / (mean_den + 1e-6)

        # ── Cluster ratio ─────────────────────────────────────
        n_clusters = int((occupied >= self.cfg.density_threshold).sum())
        cluster_ratio = n_clusters / max(n_occupied, 1)

        # ── Shannon entropy ───────────────────────────────────
        p = occupied / n
        entropy = float(-np.sum(p * np.log2(p + 1e-10)))
        max_entropy = float(np.log2(vx * vy * vz + 1))
        entropy_norm = entropy / (max_entropy + 1e-6)

        # ── bbox volume (normalized) ──────────────────────────
        log_vol = float(np.log10(bbox_vol))
        vol_norm = (log_vol + self.cfg.log_volume_offset) / self.cfg.max_log_volume
        vol_norm = float(np.clip(vol_norm, 0.0, 1.0))

        # ── Assemble 8-dim fingerprint ────────────────────────
        features = np.array([
            np.clip(mean_den / n, 0.0, 1.0),     # [0] density_mean
            np.clip(cv_den, 0.0, 1.0),            # [1] density_std (CV)
            np.clip(entropy_norm, 0.0, 1.0),      # [2] local_entropy
            spread[0] / max_dim,                  # [3] centroid_spread_x
            spread[1] / max_dim,                  # [4] centroid_spread_y
            spread[2] / max_dim,                  # [5] centroid_spread_z
            np.clip(cluster_ratio, 0.0, 1.0),     # [6] cluster_ratio
            vol_norm,                             # [7] bbox_volume
        ], dtype=np.float32)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if latency_ms > 0.5:
            logger.warning(
                "Fingerprint extraction %.2fms > 0.5ms budget (N=%d)", latency_ms, n
            )

        return FingerprintResult(
            features=features,
            latency_ms=latency_ms,
            n_points=n,
            n_occupied_voxels=n_occupied,
            bbox=(float(xmin), float(xmax), float(ymin), float(ymax), float(zmin), float(zmax)),
        )

    def benchmark(self, points: np.ndarray, n_trials: int = 100) -> dict:
        """
        Run N_TRIALS extractions and report latency statistics.
        Used for Phase A verification that latency < 0.5ms.
        """
        latencies = []
        for _ in range(n_trials):
            result = self.extract(points)
            latencies.append(result.latency_ms)

        latencies_arr = np.array(latencies)
        stats = {
            "n_trials":   n_trials,
            "n_points":   len(points),
            "mean_ms":    float(np.mean(latencies_arr)),
            "median_ms":  float(np.median(latencies_arr)),
            "p95_ms":     float(np.percentile(latencies_arr, 95)),
            "p99_ms":     float(np.percentile(latencies_arr, 99)),
            "min_ms":     float(np.min(latencies_arr)),
            "max_ms":     float(np.max(latencies_arr)),
            "pass_budget": bool(np.percentile(latencies_arr, 99) < 0.5),
        }
        logger.info(
            "Fingerprint benchmark: median=%.3fms, p99=%.3fms, budget_pass=%s",
            stats["median_ms"], stats["p99_ms"], stats["pass_budget"]
        )
        return stats


def main() -> None:
    """CLI benchmark: python fingerprint_cpu.py --n-points 120000 --trials 200"""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Fingerprint CPU benchmark")
    parser.add_argument("--n-points",  type=int,   default=120_000)
    parser.add_argument("--trials",    type=int,   default=200)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--output-dir", type=str,   default="results/csvs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Synthetic KITTI-like cloud: Gaussian + uniform noise
    rng = np.random.default_rng(42)
    points = rng.standard_normal((args.n_points, 3)).astype(np.float32)
    points[:, 0] *= 20; points[:, 1] *= 20; points[:, 2] *= 2  # rough KITTI scale

    extractor = FingerprintExtractor(FingerprintConfig(voxel_size=args.voxel_size))
    stats = extractor.benchmark(points, n_trials=args.trials)

    print(json.dumps(stats, indent=2))

    # Save result
    import os, csv
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "fingerprint_cpu_latency.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats.keys())
        w.writeheader()
        w.writerow(stats)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
