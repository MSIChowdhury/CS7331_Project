"""Scene-transition analysis for optimal kernel configuration changes."""

from __future__ import annotations

import numpy as np


def config_change_rate(config_ids: np.ndarray) -> float:
    ids = np.asarray(config_ids)
    if len(ids) < 2:
        return 0.0
    return float(np.mean(ids[1:] != ids[:-1]))


def fingerprint_delta(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    if len(arr) < 2:
        return np.zeros(0, dtype=np.float64)
    return np.linalg.norm(arr[1:] - arr[:-1], axis=1)
