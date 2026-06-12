"""APOLLO policy training helpers."""

from __future__ import annotations


def compute_constraint_usage(metrics: dict[str, float]) -> float:
    values = [
        abs(metrics.get("map_delta", 0.0)),
        abs(metrics.get("recall_delta", 0.0)),
        abs(metrics.get("specificity_delta", 0.0)),
        max(metrics.get("fppi_delta", 0.0), 0.0),
    ]
    return max(values) if values else 0.0


def compute_reward(
    current_metrics: dict[str, float],
    previous_metrics: dict[str, float],
    baseline_at_step: dict[str, float],
    hardware_target: str,
) -> float:
    if hardware_target not in {"latency", "energy"}:
        raise ValueError("hardware_target must be 'latency' or 'energy'")
    gain_key = hardware_target + "_gain"
    apollo_gain = current_metrics.get(gain_key, current_metrics.get("throughput_gain", 1.0))
    baseline_gain = baseline_at_step.get(gain_key, baseline_at_step.get("throughput_gain", 1.0))
    budget_used = compute_constraint_usage(current_metrics)
    if budget_used > 1.0:
        return -1.0
    return (apollo_gain - baseline_gain) / (budget_used + 1e-6)
