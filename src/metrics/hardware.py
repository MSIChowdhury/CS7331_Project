"""Hardware measurement helpers for Blackwell experiments."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

from src.common import HardwareMetrics


def measure_latency_ms(
    fn: Callable[[], object],
    warmup_runs: int = 10,
    measurement_runs: int = 100,
    synchronize: Callable[[], object] | None = None,
) -> dict[str, float]:
    for _ in range(warmup_runs):
        fn()
    if synchronize:
        synchronize()
    samples: list[float] = []
    for _ in range(measurement_runs):
        start = time.perf_counter()
        fn()
        if synchronize:
            synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    p95_index = min(len(samples) - 1, int(round(0.95 * (len(samples) - 1))))
    return {
        "latency_median_ms": statistics.median(samples) if samples else 0.0,
        "latency_p95_ms": samples[p95_index] if samples else 0.0,
    }


def measure_gpu_energy_mj(fn: Callable[[], object], passes: int = 200) -> float:
    try:
        import pynvml
    except ImportError as exc:
        raise RuntimeError("pynvml is required for GPU energy measurement") from exc

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    for _ in range(passes):
        fn()
    end_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    return max(float(end_mj - start_mj) / max(passes, 1), 0.0)


def build_hardware_metrics(
    latency_median_ms: float,
    latency_p95_ms: float,
    baseline_latency_ms: float | None = None,
    gpu_energy_mj: float = 0.0,
    peak_memory_mb: float = 0.0,
) -> HardwareMetrics:
    throughput_fps = 1000.0 / latency_median_ms if latency_median_ms > 0 else 0.0
    throughput_gain = (
        baseline_latency_ms / latency_median_ms
        if baseline_latency_ms and latency_median_ms > 0
        else 1.0
    )
    return HardwareMetrics(
        latency_median_ms=latency_median_ms,
        latency_p95_ms=latency_p95_ms,
        throughput_fps=throughput_fps,
        throughput_gain=throughput_gain,
        gpu_energy_mj=gpu_energy_mj,
        peak_memory_mb=peak_memory_mb,
    )
