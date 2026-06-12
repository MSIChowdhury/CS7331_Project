"""Greedy precision assignment ranked by multi-metric sensitivity."""

from __future__ import annotations

from src.apollo.constraints import ConstraintBudget
from src.common import ResultRow
from src.metrics.sensitivity_score import multi_metric_sensitivity_score


def rank_by_multi_metric_sensitivity(rows: list[ResultRow]) -> list[ResultRow]:
    return sorted(
        rows,
        key=lambda row: multi_metric_sensitivity_score(
            row.map_delta,
            row.recall_delta,
            row.specificity_delta,
            row.throughput_gain,
        ),
    )


def choose_under_budget(rows: list[ResultRow], budget: ConstraintBudget | None = None) -> list[ResultRow]:
    budget = budget or ConstraintBudget()
    chosen: list[ResultRow] = []
    map_used = recall_used = specificity_used = fppi_used = 0.0
    for row in rank_by_multi_metric_sensitivity(rows):
        next_map = map_used + abs(row.map_delta)
        next_recall = recall_used + abs(row.recall_delta)
        next_specificity = specificity_used + abs(row.specificity_delta)
        next_fppi = fppi_used + max(row.fppi_delta, 0.0)
        if (
            next_map <= budget.map_drop_max
            and next_recall <= budget.recall_drop_max
            and next_specificity <= budget.specificity_drop_max
            and next_fppi <= budget.fppi_increase_max
        ):
            chosen.append(row)
            map_used = next_map
            recall_used = next_recall
            specificity_used = next_specificity
            fppi_used = next_fppi
    return chosen
