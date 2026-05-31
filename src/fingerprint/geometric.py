"""CPU-side 8-dimensional geometric fingerprint for LiDAR scans."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)

FINGERPRINT_DIM = 8


@dataclass
class FingerprintConfig:
    voxel_size_m: float = 0.5
    density_threshold_points: float = 5.0
    max_log_volume: float = 9.0
    log_volume_offset: float = 3.0


@dataclass
class FingerprintResult:
    features: np.ndarray
    observed_latency_ms: float
    n_points: int
    occupied_voxels: int
    bbox: tuple[float, float, float, float, float, float]


class GeometricFingerprintExtractor:
    """Vectorized NumPy extractor for the geometry context used by RQ2 and RQ3."""

    def __init__(self, config: FingerprintConfig | None = None) -> None:
        self.config = config or FingerprintConfig()

    def extract(self, points: np.ndarray) -> FingerprintResult:
        start = time.perf_counter()
        pts = np.asarray(points[:, :3], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N,3), observed {pts.shape}")
        if len(pts) == 0:
            return FingerprintResult(np.zeros(FINGERPRINT_DIM, dtype=np.float32), 0.0, 0, 0, (0, 0, 0, 0, 0, 0))

        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        spread = np.maximum(maxs - mins, 1.0e-6)
        max_dim = float(spread.max())
        bbox_volume = float(np.prod(spread))

        voxel_size = self.config.voxel_size_m
        dims = np.ceil(spread / voxel_size).astype(np.int64) + 1
        indices = np.floor((pts - mins) / voxel_size).astype(np.int64)
        indices = np.minimum(np.maximum(indices, 0), dims - 1)
        linear = indices[:, 2] * dims[1] * dims[0] + indices[:, 1] * dims[0] + indices[:, 0]

        _, counts = np.unique(linear, return_counts=True)
        counts = counts.astype(np.float32)
        occupied = int(len(counts))

        mean_density = float(counts.mean()) if occupied else 0.0
        std_density = float(counts.std()) if occupied > 1 else 0.0
        density_cv = std_density / (mean_density + 1.0e-6)
        cluster_ratio = float(np.mean(counts >= self.config.density_threshold_points)) if occupied else 0.0

        probabilities = counts / float(len(pts))
        entropy = float(-np.sum(probabilities * np.log2(probabilities + 1.0e-10)))
        max_entropy = float(np.log2(np.prod(dims) + 1.0))
        entropy_norm = entropy / (max_entropy + 1.0e-6)

        log_volume = float(np.log10(max(bbox_volume, 1.0e-6)))
        volume_norm = (log_volume + self.config.log_volume_offset) / self.config.max_log_volume

        features = np.array(
            [
                np.clip(mean_density / float(len(pts)), 0.0, 1.0),
                np.clip(density_cv, 0.0, 1.0),
                np.clip(entropy_norm, 0.0, 1.0),
                spread[0] / max_dim,
                spread[1] / max_dim,
                spread[2] / max_dim,
                np.clip(cluster_ratio, 0.0, 1.0),
                np.clip(volume_norm, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        observed_latency_ms = (time.perf_counter() - start) * 1000.0
        return FingerprintResult(
            features=features,
            observed_latency_ms=observed_latency_ms,
            n_points=len(pts),
            occupied_voxels=occupied,
            bbox=(float(mins[0]), float(maxs[0]), float(mins[1]), float(maxs[1]), float(mins[2]), float(maxs[2])),
        )

    def benchmark(self, points: np.ndarray, trials: int) -> dict:
        latencies = []
        result = None
        for _ in range(trials):
            result = self.extract(points)
            latencies.append(result.observed_latency_ms)
        arr = np.asarray(latencies, dtype=np.float64)
        assert result is not None
        return {
            "method": "geometric_fingerprint_cpu",
            "dataset": "synthetic_kitti_like",
            "sequence": -1,
            "n_points": int(result.n_points),
            "config_id": -1,
            "observed_latency_median_ms": float(np.median(arr)),
            "observed_latency_p95_ms": float(np.percentile(arr, 95)),
            "observed_latency_std_ms": float(np.std(arr)),
            "occupied_voxels": int(result.occupied_voxels),
            "feature_density_mean": float(result.features[0]),
            "feature_density_std": float(result.features[1]),
            "feature_local_entropy": float(result.features[2]),
            "feature_centroid_spread_x": float(result.features[3]),
            "feature_centroid_spread_y": float(result.features[4]),
            "feature_centroid_spread_z": float(result.features[5]),
            "feature_cluster_ratio": float(result.features[6]),
            "feature_bbox_volume": float(result.features[7]),
        }


def load_config(path: Path) -> FingerprintConfig:
    if not path.exists():
        return FingerprintConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    fp = raw.get("fingerprint", {})
    return FingerprintConfig(
        voxel_size_m=float(fp.get("voxel_size_m", 0.5)),
        density_threshold_points=float(fp.get("density_threshold_points", 5.0)),
    )


def synthetic_kitti_like(n_points: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = rng.standard_normal((n_points, 3)).astype(np.float32)
    points[:, 0] *= 20.0
    points[:, 1] *= 20.0
    points[:, 2] *= 2.0
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the geometric fingerprint extractor.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/csvs"))
    parser.add_argument("--n-points", type=int, default=120_000)
    parser.add_argument("--trials", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    extractor = GeometricFingerprintExtractor(load_config(args.config))
    row = extractor.benchmark(synthetic_kitti_like(args.n_points), args.trials)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "fingerprint_cpu_latency.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    logger.info("We observe fingerprint latency rows in %s", path)


if __name__ == "__main__":
    main()
