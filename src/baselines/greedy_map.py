"""Greedy precision assignment ranked by mAP-only sensitivity."""

from __future__ import annotations

from src.common import ResultRow
from src.metrics.sensitivity_score import sensitivity_score


def rank_by_map_sensitivity(rows: list[ResultRow]) -> list[ResultRow]:
    return sorted(
        rows,
        key=lambda row: sensitivity_score(row.map_delta, row.throughput_gain),
    )


def choose_under_map_budget(rows: list[ResultRow], map_drop_max: float) -> list[ResultRow]:
    chosen: list[ResultRow] = []
    used = 0.0
    for row in rank_by_map_sensitivity(rows):
        next_used = used + abs(row.map_delta)
        if next_used <= map_drop_max:
            chosen.append(row)
            used = next_used
    return chosen
