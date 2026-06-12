"""Image-level specificity and false-positive-rate metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def compute_specificity(
    predictions: Iterable[dict],
    ground_truth: Iterable[dict],
    image_ids: Iterable[int | str],
    confidence_threshold: float,
) -> dict[str, float]:
    gt_by_image_class: set[tuple[int | str, int | str]] = {
        (item["image_id"], item["category_id"]) for item in ground_truth
    }
    pred_by_image_class: set[tuple[int | str, int | str]] = {
        (item["image_id"], item["category_id"])
        for item in predictions
        if float(item.get("score", 1.0)) >= confidence_threshold
    }
    classes = {cls for _, cls in gt_by_image_class | pred_by_image_class}
    tn = 0
    fp = 0
    for image_id in image_ids:
        for cls in classes:
            key = (image_id, cls)
            has_gt = key in gt_by_image_class
            has_pred = key in pred_by_image_class
            if not has_gt and not has_pred:
                tn += 1
            elif not has_gt and has_pred:
                fp += 1
    denom = tn + fp
    specificity = tn / denom if denom else 1.0
    return {
        "specificity": specificity,
        "false_positive_rate": 1.0 - specificity,
        "tn_images": float(tn),
        "fp_images": float(fp),
    }


def false_positives_per_image(predictions: Iterable[dict], image_ids: Iterable[int | str]) -> float:
    image_list = list(image_ids)
    if not image_list:
        return 0.0
    fp_count = sum(1 for item in predictions if not item.get("matched", False))
    return fp_count / len(image_list)
