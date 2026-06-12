import math

from src.metrics.sensitivity_score import multi_metric_sensitivity_score, sensitivity_score


def test_sensitivity_score_returns_inf_without_speedup():
    assert math.isinf(sensitivity_score(0.2, 1.0))


def test_sensitivity_score_uses_absolute_accuracy_cost():
    assert sensitivity_score(-0.2, 1.5) == sensitivity_score(0.2, 1.5)


def test_multi_metric_sensitivity_combines_weighted_costs():
    value = multi_metric_sensitivity_score(0.2, 0.1, 0.05, 1.5)
    assert round(value, 6) == 0.28
