"""Inter-layer sensitivity interaction analysis for Finding 3."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InteractionMeasurement:
    upstream_layer: str
    downstream_layer: str
    baseline_sensitivity: float
    conditioned_sensitivity: float

    @property
    def relative_change(self) -> float:
        denom = abs(self.baseline_sensitivity)
        if denom <= 1e-12:
            return 0.0
        return abs(self.conditioned_sensitivity - self.baseline_sensitivity) / denom


def interaction_fraction(
    measurements: list[InteractionMeasurement],
    change_threshold: float = 0.15,
) -> float:
    if not measurements:
        return 0.0
    affected = sum(1 for item in measurements if item.relative_change > change_threshold)
    return affected / len(measurements)


def finding3_confirmed(
    measurements: list[InteractionMeasurement],
    change_threshold: float = 0.15,
    fraction_threshold: float = 0.20,
) -> bool:
    return interaction_fraction(measurements, change_threshold) >= fraction_threshold
