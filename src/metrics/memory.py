"""Memory metrics: peak allocation, bandwidth estimate, and Nsight CSV parsing."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class MemoryMetrics:
    peak_alloc_mb: float
    observed_bw_gbs: float
    bw_util_pct: float
    l2_hit_rate_pct: float | None = None


def estimate_icp_bandwidth(
    n_points: int,
    latency_ms: float,
    bytes_per_element: int,
    peak_bw_gbs: float = 960.0,
) -> tuple[float, float]:
    bytes_per_point = (3 + 24) * bytes_per_element + 24
    latency_s = max(latency_ms, 1.0e-9) / 1000.0
    observed_bw_gbs = (bytes_per_point * n_points) / (latency_s * 1.0e9)
    return observed_bw_gbs, observed_bw_gbs / peak_bw_gbs * 100.0


def measure_peak_torch_allocation(callable_obj, *args, **kwargs) -> float:
    try:
        import torch
    except ImportError:
        logger.warning("torch unavailable; peak allocation metric is disabled")
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.reset_peak_memory_stats()
    callable_obj(*args, **kwargs)
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / 1024**2)


def parse_ncu_l2_hit_rate(csv_path: Path) -> float | None:
    """Parse an Nsight Compute CSV and return the first L2 hit-rate metric."""
    if not Path(csv_path).exists():
        return None
    with Path(csv_path).open("r", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(row for row in fh if not row.startswith("#"))
        for row in reader:
            joined = " ".join(str(value) for value in row.values())
            if "l2" not in joined.lower() or "hit" not in joined.lower():
                continue
            for value in row.values():
                try:
                    numeric = float(str(value).replace("%", "").strip())
                    if 0.0 <= numeric <= 100.0:
                        return numeric
                except ValueError:
                    continue
    return None
