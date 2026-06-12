"""FLOPs proxy analysis for Finding 2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FlopsProxyFit:
    slope: float
    intercept: float
    r2: float
    mae: float


def fit_flops_proxy(flops_ratios: list[float], actual_speedups: list[float]) -> FlopsProxyFit:
    if len(flops_ratios) != len(actual_speedups):
        raise ValueError("flops_ratios and actual_speedups must have equal length")
    if not flops_ratios:
        return FlopsProxyFit(0.0, 0.0, 0.0, 0.0)
    x_mean = sum(flops_ratios) / len(flops_ratios)
    y_mean = sum(actual_speedups) / len(actual_speedups)
    denom = sum((x - x_mean) ** 2 for x in flops_ratios)
    slope = 0.0 if denom == 0 else sum((x - x_mean) * (y - y_mean) for x, y in zip(flops_ratios, actual_speedups)) / denom
    intercept = y_mean - slope * x_mean
    predicted = [slope * x + intercept for x in flops_ratios]
    ss_res = sum((y - y_hat) ** 2 for y, y_hat in zip(actual_speedups, predicted))
    ss_tot = sum((y - y_mean) ** 2 for y in actual_speedups)
    r2 = 1.0 if ss_tot == 0 else 1.0 - (ss_res / ss_tot)
    mae = sum(abs(y - y_hat) for y, y_hat in zip(actual_speedups, predicted)) / len(predicted)
    return FlopsProxyFit(slope=slope, intercept=intercept, r2=r2, mae=mae)


def finding2_confirmed(fit: FlopsProxyFit, threshold: float = 0.65) -> bool:
    return fit.r2 < threshold
