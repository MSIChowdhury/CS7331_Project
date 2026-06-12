"""Performance landscape aggregation helpers."""

from __future__ import annotations

from collections import defaultdict

from src.common import ResultRow


def layer_type_summary(rows: list[ResultRow]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[ResultRow]] = defaultdict(list)
    for row in rows:
        grouped[row.layer_type].append(row)
    summary: dict[str, dict[str, float]] = {}
    for layer_type, values in grouped.items():
        count = len(values)
        summary[layer_type] = {
            "count": float(count),
            "mean_sensitivity": sum(row.sensitivity_score for row in values) / count,
            "mean_multimetric_sensitivity": sum(row.multi_metric_sensitivity for row in values) / count,
            "mean_throughput_gain": sum(row.throughput_gain for row in values) / count,
        }
    return summary
