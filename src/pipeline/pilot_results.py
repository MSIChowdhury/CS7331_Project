"""Pilot schema and summaries; missing accuracy/energy are never encoded as zero."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import statistics


@dataclass(frozen=True)
class ResultRow:
    frame_id: str
    backbone_precision: str
    stage: str
    measurement: str
    latency_median_ms: float | None
    latency_p95_ms: float | None
    cuda_median_ms: float | None
    repeats: int
    warmup: int
    experiment: str = "pilot"
    evaluation_mode: str = "batch"
    pipeline: str = "pointpillars"
    dataset: str = "kitti"
    backend: str = "tensorrt"
    autotuner_mode: str = "none"
    map_metric: float | None = None
    gpu_energy_mj: float | None = None
    accuracy_metric: str | None = None
    metric_class: str | None = None
    metric_difficulty: str | None = None
    cpu_energy_mj: float | None = None
    cuda_p95_ms: float | None = None

    def to_dict(self):
        return asdict(self)


def percentile(values, q):
    ordered = sorted(values)
    if not ordered or not 0 <= q <= 1:
        raise ValueError("Nonempty samples and percentile in [0, 1] required")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def compute_hours(full_pipeline_ms, frames=500, configs=4, tiers=6, repeats=100,
                  warmup=10, ablation_variants=5, padding=2.5):
    if not full_pipeline_ms or any(not math.isfinite(x) or x <= 0 for x in full_pipeline_ms):
        raise ValueError("Compute estimate requires positive finite full-pipeline timings")
    seconds = statistics.mean(full_pipeline_ms) / 1000
    # Include full + four ablations explicitly. Averaging stage latencies would
    # underestimate total compute. Assume full cost for each ablation (conservative).
    sweep = seconds * frames * configs * tiers * (repeats + warmup) * ablation_variants / 3600
    return dict(seconds_per_frame=seconds, sweep_gpu_hours=sweep,
                padded_gpu_hours=sweep * padding, padding=padding,
                frames_per_config=frames, configs=configs, tiers=tiers,
                repeats=repeats, warmup=warmup, ablation_variants=ablation_variants,
                caveat="PointPillars/KITTI extrapolation; other backbones may cost more. "
                       "Padding estimates accuracy, autotuner and profiler passes; "
                       "it does not include checkpoint training or setup/download time.")
