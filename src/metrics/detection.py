"""Detection metric helpers.

Full COCO evaluation is delegated to pycocotools when annotations and prediction
JSON files are available. Lightweight precision/recall helpers are kept pure
Python so unit tests and dry-runs do not require datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Detection:
    image_id: int | str
    category_id: int | str
    score: float = 1.0
    matched: bool = False


def compute_precision_recall_at_optimal(
    predictions: Iterable[Detection | dict],
    ground_truth_count: int,
) -> dict[str, float]:
    """Compute precision, recall, and F1 at the best confidence threshold."""
    items = sorted((_as_detection(pred) for pred in predictions), key=lambda x: x.score, reverse=True)
    if ground_truth_count <= 0:
        false_positives = len(items)
        return {
            "precision": 1.0 if false_positives == 0 else 0.0,
            "recall": 1.0,
            "f1": 1.0 if false_positives == 0 else 0.0,
            "optimal_conf": 1.0,
            "auc_pr": 0.0,
        }

    best = {"precision": 0.0, "recall": 0.0, "f1": -1.0, "optimal_conf": 0.0}
    tp = 0
    fp = 0
    curve: list[tuple[float, float]] = []
    for pred in items:
        if pred.matched:
            tp += 1
        else:
            fp += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / ground_truth_count
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        curve.append((recall, precision))
        if f1 > best["f1"]:
            best = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "optimal_conf": pred.score,
            }
    best["auc_pr"] = _auc_pr(curve)
    return best


def evaluate_coco(annotations_json: str, predictions_json: str) -> dict[str, float]:
    """Run pycocotools COCO evaluation and return the AP summary metrics."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("pycocotools is required for COCO evaluation") from exc

    coco_gt = COCO(annotations_json)
    coco_dt = coco_gt.loadRes(predictions_json)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats
    return {
        "map_50_95": float(stats[0]),
        "map_50": float(stats[1]),
        "map_75": float(stats[2]),
        "map_s": float(stats[3]),
        "map_m": float(stats[4]),
        "map_l": float(stats[5]),
    }


def _as_detection(value: Detection | dict) -> Detection:
    if isinstance(value, Detection):
        return value
    return Detection(
        image_id=value.get("image_id", ""),
        category_id=value.get("category_id", ""),
        score=float(value.get("score", 1.0)),
        matched=bool(value.get("matched", False)),
    )


def _auc_pr(curve: list[tuple[float, float]]) -> float:
    if len(curve) < 2:
        return 0.0
    curve = sorted(curve)
    area = 0.0
    prev_recall, prev_precision = curve[0]
    for recall, precision in curve[1:]:
        area += (recall - prev_recall) * ((precision + prev_precision) / 2.0)
        prev_recall, prev_precision = recall, precision
    return max(area, 0.0)
