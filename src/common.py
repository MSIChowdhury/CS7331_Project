"""Shared dataclasses and constants for APOLLO."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


PRECISIONS = ("fp16", "fp8", "fp4")

FOCUS_CLASSES = {
    "person": "small, often occluded",
    "car": "large, high confidence",
    "bicycle": "thin structure",
    "dog": "texture-heavy",
    "cell phone": "very small",
    "traffic light": "small, color-dependent",
    "chair": "occluded and cluttered",
    "book": "very small, often grouped",
}


@dataclass(slots=True)
class HardwareMetrics:
    latency_median_ms: float = 0.0
    latency_p95_ms: float = 0.0
    throughput_fps: float = 0.0
    throughput_gain: float = 1.0
    gpu_energy_mj: float = 0.0
    peak_memory_mb: float = 0.0
    bw_utilization_pct: float = 0.0
    flop_utilization_pct: float = 0.0
    roofline_bound: str = "unknown"


@dataclass(slots=True)
class ResultRow:
    experiment: str = ""
    network: str = ""
    dataset: str = ""
    layer_name: str = ""
    layer_type: str = ""
    precision: str = "fp16"
    map_50_95: float = 0.0
    map_50: float = 0.0
    map_75: float = 0.0
    map_s: float = 0.0
    map_m: float = 0.0
    map_l: float = 0.0
    precision_score: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    auc_pr: float = 0.0
    specificity: float = 0.0
    false_positive_rate: float = 0.0
    fppi: float = 0.0
    lamr: float = 0.0
    map_delta: float = 0.0
    recall_delta: float = 0.0
    specificity_delta: float = 0.0
    fppi_delta: float = 0.0
    latency_median_ms: float = 0.0
    latency_p95_ms: float = 0.0
    throughput_fps: float = 0.0
    throughput_gain: float = 1.0
    gpu_energy_mj: float = 0.0
    peak_memory_mb: float = 0.0
    bw_utilization_pct: float = 0.0
    flop_utilization_pct: float = 0.0
    roofline_bound: str = "unknown"
    sensitivity_score: float = 0.0
    multi_metric_sensitivity: float = 0.0

    @classmethod
    def csv_header(cls) -> list[str]:
        return [field.name for field in fields(cls)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ResultRow":
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in row.items() if key in known})


@dataclass(slots=True)
class LayerFeatures:
    layer_name: str
    layer_type_onehot: list[float]
    kernel_size: float = 0.0
    in_channels_log: float = 0.0
    out_channels_log: float = 0.0
    channel_ratio: float = 0.0
    spatial_resolution: float = 0.0
    flops_log: float = 0.0
    params_log: float = 0.0
    arithmetic_intensity: float = 0.0
    depth_normalized: float = 0.0
    is_in_residual: bool = False
    is_before_fusion: bool = False
    is_after_fusion: bool = False
    current_precision: int = 0
    target_precision: int = 0
    observed_latency_gain: float = 0.0
    observed_energy_gain: float = 0.0
    observed_map_delta: float = 0.0
    observed_recall_delta: float = 0.0
    observed_specificity_delta: float = 0.0
    observed_fppi_delta: float = 0.0
    measurement_count: int = 0

    @classmethod
    def empty(cls, layer_name: str, layer_type_count: int = 10) -> "LayerFeatures":
        return cls(layer_name=layer_name, layer_type_onehot=[0.0] * layer_type_count)

    def to_vector(self, feature_dim: int = 32) -> list[float]:
        vector: list[float] = []
        vector.extend(self.layer_type_onehot)
        vector.extend(
            [
                self.kernel_size,
                self.in_channels_log,
                self.out_channels_log,
                self.channel_ratio,
                self.spatial_resolution,
                self.flops_log,
                self.params_log,
                self.arithmetic_intensity,
                self.depth_normalized,
                float(self.is_in_residual),
                float(self.is_before_fusion),
                float(self.is_after_fusion),
                float(self.current_precision),
                float(self.target_precision),
                self.observed_latency_gain,
                self.observed_energy_gain,
                self.observed_map_delta,
                self.observed_recall_delta,
                self.observed_specificity_delta,
                self.observed_fppi_delta,
                float(self.measurement_count),
            ]
        )
        if len(vector) < feature_dim:
            vector.extend([0.0] * (feature_dim - len(vector)))
        return vector[:feature_dim]
