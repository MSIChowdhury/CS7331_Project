"""Registration quality guard metrics."""

from __future__ import annotations

import numpy as np


def relative_translation_error(estimated: np.ndarray, ground_truth: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(estimated)[:3, 3] - np.asarray(ground_truth)[:3, 3]))


def relative_rotation_error_deg(estimated: np.ndarray, ground_truth: np.ndarray) -> float:
    r_est = np.asarray(estimated)[:3, :3]
    r_gt = np.asarray(ground_truth)[:3, :3]
    delta = r_est @ r_gt.T
    trace_value = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace_value)))


def absolute_trajectory_error(estimated_poses: np.ndarray, ground_truth_poses: np.ndarray) -> float:
    estimated = np.asarray(estimated_poses)
    truth = np.asarray(ground_truth_poses)
    if len(estimated) != len(truth):
        raise ValueError("estimated_poses and ground_truth_poses must have the same length")
    errors = np.linalg.norm(estimated[:, :3, 3] - truth[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(errors**2)))


def registration_recall(rte_m: np.ndarray, rre_deg: np.ndarray, rte_threshold_m: float = 0.3, rre_threshold_deg: float = 15.0) -> float:
    rte = np.asarray(rte_m)
    rre = np.asarray(rre_deg)
    if rte.shape != rre.shape:
        raise ValueError("rte_m and rre_deg must have matching shapes")
    return float(np.mean((rte < rte_threshold_m) & (rre < rre_threshold_deg)))
