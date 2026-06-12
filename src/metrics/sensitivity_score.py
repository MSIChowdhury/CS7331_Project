"""Layer sensitivity scores used by the study and greedy baselines."""

from __future__ import annotations

import math


def sensitivity_score(map_delta: float, throughput_gain: float) -> float:
    """Return accuracy cost per unit throughput gain."""
    if throughput_gain <= 1.0:
        return math.inf
    return abs(map_delta) / (throughput_gain - 1.0)


def multi_metric_sensitivity_score(
    map_delta: float,
    recall_delta: float,
    specificity_delta: float,
    throughput_gain: float,
    weights: dict[str, float] | None = None,
) -> float:
    """Return weighted multi-metric cost per unit throughput gain."""
    weights = weights or {"map": 0.5, "recall": 0.3, "specificity": 0.2}
    if throughput_gain <= 1.0:
        return math.inf
    combined_cost = (
        weights["map"] * abs(map_delta)
        + weights["recall"] * abs(recall_delta)
        + weights["specificity"] * abs(specificity_delta)
    )
    return combined_cost / (throughput_gain - 1.0)
