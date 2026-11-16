"""Phase C knobs and rule-based autotuner."""
import torch
from src.autotuner.rule_based import ACTIONS, CALIBRATED_FASTER_NMS, FIXED, apply, decide, target


def test_rule_targets_follow_the_methodology_table():
    assert target("fp16", "head_nms", 90, "gpu") == FIXED  # precision other than FP4 never moves
    assert target("fp4", "backbone", 10, "gpu") == FIXED
    assert target("fp4", "head_nms", 10, "gpu") == {"nms": "gpu", "threshold": 0.5}
    assert target("fp4", "head_nms", 40, "gpu") == {"nms": "gpu", "threshold": 0.7}
    assert target("fp4", "head_nms", 35.0, "gpu") == {"nms": "gpu", "threshold": 0.5}  # strictly above the cutoff


def test_rule_moves_nms_to_the_calibrated_faster_placement():
    import pytest
    faster = CALIBRATED_FASTER_NMS["pointpillars_kitti"]
    assert faster == "cpu"  # calibration: CPU NMS faster on PP KITTI
    assert target("fp4", "head_nms", 10, faster) == FIXED  # already on CPU: no placement move
    assert decide(dict(FIXED), "fp4", "head_nms", 10, faster) is None
    with pytest.raises(ValueError):
        target("fp4", "head_nms", 10, None)


def test_rule_moves_one_knob_per_decision_placement_first():
    config = dict(FIXED)
    first = decide(config, "fp4", "head_nms", 40, "gpu")
    assert first == ("nms", "gpu") and first in ACTIONS
    config = apply(config, first)
    assert decide(config, "fp4", "head_nms", 40, "gpu") == ("threshold", 0.7)
    config = apply(config, ("threshold", 0.7))
    assert decide(config, "fp4", "head_nms", 40, "gpu") is None


def test_ineligible_moves_are_skipped_then_hold():
    no_gpu = lambda c: c["nms"] != "gpu"
    assert decide(dict(FIXED), "fp4", "head_nms", 40, "gpu", eligible=no_gpu) == ("threshold", 0.7)
    assert decide(dict(FIXED), "fp4", "head_nms", 40, "gpu", eligible=lambda c: False) is None


def _box(x, y, length=4.0, width=2.0):
    return [x, y, 0.0, length, width, 1.5, 0.0]


def test_cpu_nms_keeps_best_box_of_each_overlapping_group():
    from src.pipeline.nms_control import nms_cpu
    boxes = torch.tensor([_box(0, 0), _box(0.2, 0), _box(10, 10), _box(10.1, 10), _box(30, 0)])
    scores = torch.tensor([0.9, 0.95, 0.5, 0.6, 0.1])
    keep, _ = nms_cpu(boxes, scores, 0.1)
    assert keep.tolist() == [1, 3, 4]
    keep, _ = nms_cpu(boxes, scores, 0.1, pre_maxsize=2)  # pre_maxsize trims by score before suppression
    assert keep.tolist() == [1]


def test_configure_sets_the_knobs_openpcdet_reads():
    import pytest
    from types import SimpleNamespace
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from src.pipeline.nms_control import configure
    post = SimpleNamespace(SCORE_THRESH=0.1, NMS_CONFIG=SimpleNamespace(NMS_TYPE="nms_gpu"))
    model = SimpleNamespace(model_cfg=SimpleNamespace(POST_PROCESSING=post))
    configure(model, "cpu", 0.5)
    assert post.SCORE_THRESH == 0.5 and getattr(iou3d_nms_utils, post.NMS_CONFIG.NMS_TYPE).__name__ == "nms_cpu"
    with pytest.raises(ValueError):
        configure(model, "tpu", 0.5)
