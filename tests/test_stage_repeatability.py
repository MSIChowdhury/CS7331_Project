"""A shared encoder may isolate atomics, but cannot conceal preprocessing errors."""
from types import SimpleNamespace

import pytest
import torch

from src.pipeline.stage_harness import StageHarness


class JitterEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        return {**batch, "voxel_coords": torch.zeros(1, 4, dtype=torch.int32),
                "voxel_features": torch.tensor([[.2 + self.calls * 1e-6]])}


class TestModel(torch.nn.Module):
    __test__ = False
    def __init__(self):
        super().__init__()
        self.vfe = JitterEncoder()
        self.dense_head = lambda batch: batch

    @staticmethod
    def post_processing(batch):
        return [{"pred_boxes": torch.zeros(1, 7),
                 "pred_scores": batch["voxel_features"].flatten(),
                 "pred_labels": torch.ones(1, dtype=torch.int64)}], {}

    def forward(self, batch):
        return self.post_processing(self.vfe(batch))


class JitterHarness(StageHarness):
    def __init__(self):
        model = TestModel()
        wrapper = SimpleNamespace(model=model, config=SimpleNamespace(CLASS_NAMES=["Car"]),
                                  run=lambda raw: model(dict(raw))[0])
        super().__init__(wrapper, "dsvt", "synthetic_unit_test")
        self.bad_preprocessing = False

    def preprocess(self, raw):
        batch = dict(raw)
        if self.bad_preprocessing:
            batch["points"] = batch["points"] + 1
        return batch

    def encode(self, batch):
        return self.model.vfe(batch)

    def backbone(self, batch):
        return batch


def raw():
    return {"points": torch.zeros(1, 5), "batch_size": 1}


def test_encoder_override_exists_only_during_equivalence_check():
    harness = JitterHarness()
    harness.check_frame(raw())
    assert harness.validation["encoder_override_removed"]
    assert harness.validation["equivalence_atol"]["pred_scores"] == 1e-6
    assert not harness.model.vfe._forward_hooks
    first = harness.wrapper.run(raw())[0]["pred_scores"]
    second = harness.wrapper.run(raw())[0]["pred_scores"]
    assert not torch.equal(first, second)


def test_frozen_encoder_cannot_hide_wrong_preprocessing_and_hook_is_removed_on_failure():
    harness = JitterHarness()
    harness.bad_preprocessing = True
    with pytest.raises(AssertionError):
        harness.check_frame(raw())
    assert not harness.model.vfe._forward_hooks


def test_incorrect_cached_encoder_still_changes_predictions():
    harness = JitterHarness()
    cache, _, _ = harness.check_frame(raw())
    expected = cache["head_nms"][0]["pred_scores"]
    cache["encode"] = {**cache["encode"], "voxel_features": torch.tensor([[.9]])}
    actual = harness.run(raw(), "encode", cache)[0]["pred_scores"]
    with pytest.raises(AssertionError):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
