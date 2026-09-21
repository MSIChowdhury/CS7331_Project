"""Measurement-integrity tests runnable in the small Docker data-tools target."""
import math

import pytest

from scripts.prepare_pilot_data import select_frames
from src.pipeline.pilot_results import ResultRow, compute_hours, percentile


def test_frame_selection_is_fixed_and_disjoint():
    train = [f"{i:06d}" for i in range(200)]
    val = [f"{i:06d}" for i in range(200, 400)]
    first = select_frames(train, val)
    assert first == select_frames(train, val)
    assert len(first[0]) == len(first[1]) == 50
    assert not set(first[0]) & set(first[1])
    with pytest.raises(ValueError, match="overlap"):
        select_frames(train, train)


def test_compute_estimate_counts_all_tiers_ablations_and_warmup():
    estimate = compute_hours([10, 30])
    assert estimate["seconds_per_frame"] == pytest.approx(.02)
    assert estimate["sweep_gpu_hours"] == pytest.approx(.02 * 500 * 4 * 6 * 110 * 5 / 3600)
    assert estimate["padded_gpu_hours"] == pytest.approx(estimate["sweep_gpu_hours"] * 2.5)


@pytest.mark.parametrize("values", [[], [0], [-1], [math.nan], [math.inf]])
def test_estimate_rejects_missing_or_invalid_measurements(values):
    with pytest.raises(ValueError):
        compute_hours(values)


def test_pilot_does_not_invent_accuracy_or_energy():
    row = ResultRow("000001", "fp16", "full", "full", 10, 11, 9, 100, 10)
    assert row.to_dict()["pipeline"] == "pointpillars"
    assert row.map_metric is None and row.gpu_energy_mj is None


def test_p95_linear_interpolation():
    assert percentile([10, 20, 30, 40, 50], .95) == pytest.approx(48)
