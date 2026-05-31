"""CUDA-event latency measurement helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LatencyMetrics:
    observed_latency_median_ms: float
    observed_latency_p95_ms: float
    observed_latency_std_ms: float
    fps: float
    available: bool = True


def measure_latency(kernel_fn, inputs, n_warmup: int = 10, n_measure: int = 100) -> LatencyMetrics:
    try:
        import torch
    except ImportError:
        logger.warning("torch unavailable; CUDA-event timing is disabled")
        return LatencyMetrics(0.0, 0.0, 0.0, 0.0, available=False)

    if not torch.cuda.is_available():
        logger.warning("CUDA unavailable; CUDA-event timing is disabled")
        return LatencyMetrics(0.0, 0.0, 0.0, 0.0, available=False)

    input_list = list(inputs)
    for inp in input_list[:n_warmup]:
        kernel_fn(inp)
    torch.cuda.synchronize()

    times = []
    measure_inputs = input_list[:n_measure]
    for inp in measure_inputs:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        kernel_fn(inp)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    arr = np.asarray(times, dtype=np.float64)
    median = float(np.median(arr)) if len(arr) else 0.0
    return LatencyMetrics(
        observed_latency_median_ms=median,
        observed_latency_p95_ms=float(np.percentile(arr, 95)) if len(arr) else 0.0,
        observed_latency_std_ms=float(np.std(arr)) if len(arr) else 0.0,
        fps=1000.0 / median if median > 0.0 else 0.0,
    )
