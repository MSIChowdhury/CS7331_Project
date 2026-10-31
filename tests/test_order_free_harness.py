"""Order-free detection pairing keeps labels, counts and tolerances exact while ignoring output order."""
import pytest
import torch
from src.pipeline.order_free_harness import OrderFreeStageHarness, aligned


def detections(boxes, scores, labels):
    return {"pred_boxes": torch.tensor(boxes, dtype=torch.float32), "pred_scores": torch.tensor(scores),
            "pred_labels": torch.tensor(labels)}


BASE = detections([[0, 0, 0, 1, 1, 1, 0], [5, 0, 0, 1, 1, 1, 0], [9, 9, 0, 1, 1, 1, 0]],
                  [0.96484, 0.96481, 0.5], [1, 1, 2])


def test_swapped_near_tied_detections_pair_back():
    swapped = detections([[5, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 0], [9, 9, 0, 1, 1, 1, 0]],
                         [0.96481, 0.96484, 0.5], [1, 1, 2])
    result = aligned(swapped, BASE)
    assert torch.equal(result["pred_boxes"], BASE["pred_boxes"]) and torch.equal(result["pred_scores"], BASE["pred_scores"])


def test_pairing_does_not_hide_real_box_changes():
    moved = detections([[0, 0, 0, 1, 1, 1, 0], [5.01, 0, 0, 1, 1, 1, 0], [9, 9, 0, 1, 1, 1, 0]],
                       [0.96484, 0.96481, 0.5], [1, 1, 2])
    assert float((aligned(moved, BASE)["pred_boxes"] - BASE["pred_boxes"]).abs().max()) == pytest.approx(0.01, abs=1e-5)


@pytest.mark.parametrize("labels,count", [([1, 2, 2], 3), ([1, 1], 2)])
def test_label_or_count_changes_fail(labels, count):
    changed = detections(BASE["pred_boxes"][:count].tolist(), BASE["pred_scores"][:count].tolist(), labels)
    with pytest.raises(AssertionError):
        aligned(changed, BASE)


def test_empty_detections_align():
    empty = detections(torch.zeros(0, 7).tolist(), [], [])
    empty["pred_boxes"] = empty["pred_boxes"].reshape(0, 7)
    assert aligned(empty, empty)["pred_boxes"].shape == (0, 7)


def test_only_frozen_harness_is_wrapped():
    with pytest.raises(ValueError):
        OrderFreeStageHarness.wrap(object())
