"""Meaningful checks for raw-data integrity and precision-dependent NMS workload."""
from types import SimpleNamespace
import math

import pytest
import torch

from src.metrics.measurement_validation import validate_shard_samples
from src.pipeline.nms_workload import nms_workload


def sample_fixture():
    samples = [{"frame_id": "training-test", "precision": "fp16", "measurement": "full",
                "stage": "full", "repeat": i, "wall_ms": 2., "cuda_ms": 1.} for i in range(100)]
    rows = [{"frame_id": "training-test", "backbone_precision": "fp16", "measurement": "full",
             "stage": "full", "latency_median_ms": 2., "latency_p95_ms": 2.,
             "cuda_median_ms": 1., "cuda_p95_ms": 1.}]
    return rows, samples


def test_recomputes_summary_and_rejects_wrong_percentile():
    rows, samples = sample_fixture()
    assert validate_shard_samples(rows, samples)["raw_samples"] == 100
    rows[0]["latency_p95_ms"] = 3.
    with pytest.raises(ValueError, match="disagrees"):
        validate_shard_samples(rows, samples)


def test_rejects_missing_duplicate_and_nonfinite_raw_repeats():
    rows, samples = sample_fixture()
    with pytest.raises(ValueError, match="100 unique"):
        validate_shard_samples(rows, samples[:-1])
    samples[-1]["repeat"] = 0
    with pytest.raises(ValueError, match="100 unique"):
        validate_shard_samples(rows, samples)
    samples[-1]["repeat"] = 99
    samples[-1]["cuda_ms"] = math.nan
    with pytest.raises(ValueError, match="finite"):
        validate_shard_samples(rows, samples)


def test_rejects_sample_identity_mismatch():
    rows, samples = sample_fixture()
    samples[0]["precision"] = "fp8"
    with pytest.raises(ValueError, match="identities"):
        validate_shard_samples(rows, samples)


def batch(scores, normalized=True):
    return {"batch_size": 1, "batch_cls_preds": scores, "cls_preds_normalized": normalized,
            "batch_box_preds": torch.zeros(1, 3, 7)}


def config(multi):
    return SimpleNamespace(SCORE_THRESH=.5,
        NMS_CONFIG=SimpleNamespace(MULTI_CLASSES_NMS=multi, NMS_PRE_MAXSIZE=1))


def test_class_agnostic_counts_max_class_score_and_topk_limit():
    scores = torch.tensor([[[.8, .9], [.2, .7], [.1, .3]]])
    result = nms_workload(batch(scores), config(False))
    assert result["eligible_box_class_entries"] == 2
    assert result["topk_box_class_entries"] == 1
    assert result["heads"][0]["eligible_per_nms_call"] == [2]


def test_multiclass_counts_each_class_and_normalizes_logits():
    logits = torch.tensor([[[1., 1.], [-1., 1.], [-1., -1.]]])
    result = nms_workload(batch([logits], False), config(True))
    assert result["heads"][0]["eligible_per_nms_call"] == [1, 2]
    assert result["eligible_box_class_entries"] == 3
    assert result["topk_box_class_entries"] == 2
