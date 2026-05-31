"""Performance landscape and Pareto utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pareto_mask(costs: np.ndarray) -> np.ndarray:
    efficient = np.ones(len(costs), dtype=bool)
    for idx, cost in enumerate(costs):
        if not efficient[idx]:
            continue
        dominated = np.all(costs <= cost, axis=1) & np.any(costs < cost, axis=1)
        dominated[idx] = False
        efficient[dominated] = False
    return efficient


def compute_latency_energy_pareto(
    df: pd.DataFrame,
    latency_col: str = "observed_latency_ms",
    energy_col: str = "measured_energy_mj",
) -> pd.DataFrame:
    required = {latency_col, energy_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns for Pareto analysis: {sorted(missing)}")
    mask = pareto_mask(df[[latency_col, energy_col]].to_numpy(dtype=np.float64))
    pareto = df.loc[mask].sort_values(latency_col)
    logger.info("We observe %d Pareto-efficient rows out of %d", len(pareto), len(df))
    return pareto


def load_landscape(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
