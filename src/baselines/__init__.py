"""Baseline precision assignment methods."""

from src.baselines.greedy_map import rank_by_map_sensitivity
from src.baselines.greedy_multimetric import rank_by_multi_metric_sensitivity
from src.baselines.random_search import random_assignment

__all__ = [
    "rank_by_map_sensitivity",
    "rank_by_multi_metric_sensitivity",
    "random_assignment",
]
