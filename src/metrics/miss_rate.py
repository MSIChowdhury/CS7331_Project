"""Miss-rate and FPPI helpers for detection experiments."""

from __future__ import annotations

import math
from typing import Iterable

from src.metrics.specificity import false_positives_per_image


LAMR_FPPI_POINTS = (0.01, 0.0125, 0.016, 0.02, 0.025, 0.032, 0.04, 0.05, 0.064, 0.08, 0.1)


def compute_miss_rate_fppi(
    predictions: Iterable[dict],
    ground_truth_count: int,
    image_ids: Iterable[int | str],
) -> dict[str, float | list[float]]:
    image_list = list(image_ids)
    preds = sorted(predictions, key=lambda item: float(item.get("score", 1.0)), reverse=True)
    if ground_truth_count <= 0:
        return {
            "lamr": 0.0,
            "miss_rate_at_fppi_001": 0.0,
            "miss_rate_at_fppi_01": 0.0,
            "miss_rate_at_fppi_1": 0.0,
            "fppi_curve": [false_positives_per_image(preds, image_list)],
            "mr_curve": [0.0],
        }

    tp = 0
    fp = 0
    fppi_curve: list[float] = []
    mr_curve: list[float] = []
    for pred in preds:
        if pred.get("matched", False):
            tp += 1
        else:
            fp += 1
        recall = tp / ground_truth_count
        miss_rate = max(0.0, 1.0 - recall)
        fppi = fp / max(len(image_list), 1)
        fppi_curve.append(fppi)
        mr_curve.append(miss_rate)

    return {
        "lamr": _log_average_miss_rate(fppi_curve, mr_curve),
        "miss_rate_at_fppi_001": _miss_rate_at(0.01, fppi_curve, mr_curve),
        "miss_rate_at_fppi_01": _miss_rate_at(0.1, fppi_curve, mr_curve),
        "miss_rate_at_fppi_1": _miss_rate_at(1.0, fppi_curve, mr_curve),
        "fppi_curve": fppi_curve,
        "mr_curve": mr_curve,
    }


def _miss_rate_at(target_fppi: float, fppi_curve: list[float], mr_curve: list[float]) -> float:
    if not fppi_curve:
        return 1.0
    candidates = [mr for fppi, mr in zip(fppi_curve, mr_curve) if fppi <= target_fppi]
    return min(candidates) if candidates else 1.0


def _log_average_miss_rate(fppi_curve: list[float], mr_curve: list[float]) -> float:
    rates = [max(_miss_rate_at(point, fppi_curve, mr_curve), 1e-10) for point in LAMR_FPPI_POINTS]
    return math.exp(sum(math.log(rate) for rate in rates) / len(rates))
