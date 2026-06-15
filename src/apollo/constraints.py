"""Multi-metric constraint checking for APOLLO and greedy baselines."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ConstraintBudget:
    map_drop_max: float = 0.5
    recall_drop_max: float = 0.3
    specificity_drop_max: float = 0.05
    fppi_increase_max: float = 0.1

    def as_dict(self) -> dict[str, float]:
        return {
            "map_drop_max": self.map_drop_max,
            "recall_drop_max": self.recall_drop_max,
            "specificity_drop_max": self.specificity_drop_max,
            "fppi_increase_max": self.fppi_increase_max,
        }


@dataclass(frozen=True, slots=True)
class ConstraintReport:
    passed: bool
    map_drop: float
    recall_drop: float
    specificity_drop: float
    fppi_increase: float

    @property
    def max_usage(self) -> float:
        return max(self.map_drop, self.recall_drop, self.specificity_drop, self.fppi_increase)


def check_constraints(
    baseline: object,
    current: object,
    budget: ConstraintBudget | None = None,
) -> ConstraintReport:
    budget = budget or ConstraintBudget()
    map_drop = max(0.0, _metric_value(baseline, "map_50_95") - _metric_value(current, "map_50_95"))
    recall_drop = max(0.0, _metric_value(baseline, "recall") - _metric_value(current, "recall"))
    specificity_drop = max(0.0, _metric_value(baseline, "specificity") - _metric_value(current, "specificity"))
    fppi_increase = max(0.0, _metric_value(current, "fppi") - _metric_value(baseline, "fppi"))
    passed = (
        map_drop <= budget.map_drop_max
        and recall_drop <= budget.recall_drop_max
        and specificity_drop <= budget.specificity_drop_max
        and fppi_increase <= budget.fppi_increase_max
    )
    return ConstraintReport(
        passed=passed,
        map_drop=map_drop,
        recall_drop=recall_drop,
        specificity_drop=specificity_drop,
        fppi_increase=fppi_increase,
    )


def _metric_value(metrics: object, key: str, default: float = 0.0) -> float:
    if isinstance(metrics, Mapping):
        value: Any = metrics.get(key, default)
    else:
        value = getattr(metrics, key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
