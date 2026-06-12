"""Activation calibration helpers for FP8/FP4 experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CalibrationStats:
    layer_name: str
    activation_min: float
    activation_max: float
    sample_count: int


def collect_activation_range(layer_name: str, values: list[float]) -> CalibrationStats:
    if not values:
        return CalibrationStats(layer_name, 0.0, 0.0, 0)
    return CalibrationStats(layer_name, min(values), max(values), len(values))
