"""Multi-metric constraint checking for APOLLO and greedy baselines."""

from __future__ import annotations

from dataclasses import dataclass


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
    baseline: dict[str, float],
    current: dict[str, float],
    budget: ConstraintBudget | None = None,
) -> ConstraintReport:
    budget = budget or ConstraintBudget()
    map_drop = max(0.0, baseline.get("map_50_95", 0.0) - current.get("map_50_95", 0.0))
    recall_drop = max(0.0, baseline.get("recall", 0.0) - current.get("recall", 0.0))
    specificity_drop = max(0.0, baseline.get("specificity", 0.0) - current.get("specificity", 0.0))
    fppi_increase = max(0.0, current.get("fppi", 0.0) - baseline.get("fppi", 0.0))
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
