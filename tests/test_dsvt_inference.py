"""DSVT precision boundaries preserve FP32 head input and native metadata conversion."""
import numpy as np
import pytest
import torch
from src.pipeline.dsvt import DSVTKitti
from scripts.evaluate_dsvt_kitti import verify_validation

def test_position_cast_keeps_discrete_coordinates_and_head_precision():
    embedding = torch.nn.Linear(2, 4).half()
    coordinates = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
    cast = DSVTKitti._cast_position(embedding, (coordinates,))[0]
    assert cast.dtype == embedding.weight.dtype
    torch.testing.assert_close(cast.float(), coordinates)
    wrapper = object.__new__(DSVTKitti)
    wrapper.execution = {}
    batch = {"spatial_features_2d": torch.ones(1, 4, 2, 2, dtype=torch.float16)}
    DSVTKitti._cast_head(None, (batch,))
    wrapper._verify_head(None, (batch,))
    assert wrapper.execution["head_input"]["dtype"] == "torch.float32"
    with pytest.raises(ValueError, match="FP32"):
        wrapper._verify_head(None, ({"spatial_features_2d": torch.ones(1).half()},))

def test_inference_excludes_raw_ground_truth(monkeypatch):
    from pcdet import models
    monkeypatch.setattr(models, "load_data_to_gpu", lambda batch: None)
    class Dataset:
        def prepare_data(self, data):
            assert set(data) == {"points", "frame_id"}
            return data
        def collate_batch(self, rows):
            return {"points": rows[0]["points"]}
    wrapper = object.__new__(DSVTKitti)
    wrapper.dataset = Dataset()
    from easydict import EasyDict
    wrapper.config = EasyDict(DATA_CONFIG=EasyDict(FOV_POINTS_ONLY=False))
    wrapper.model = lambda batch: ([{"pred_boxes": torch.zeros(0,7)}], {})
    raw = {"points": np.ones((2,4)), "frame_id": "000001", "gt_boxes": np.ones((1,7))}
    assert len(wrapper.run(raw)) == 1
    class LeakingDataset(Dataset):
        def prepare_data(self, data):
            return {**data, "gt_boxes": np.ones((1,7))}
    wrapper.dataset = LeakingDataset()
    with pytest.raises(ValueError, match="Ground truth"):
        wrapper.run(raw)

def test_validation_rejects_duplicate_or_incomplete_frame_pool(tmp_path):
    official = tmp_path / "val.txt"
    official.write_text("000001\n000001\n")
    manifest = {"roles": {"full_validation": ["000001"]}, "files": []}
    with pytest.raises(ValueError, match="provenance mismatch"):
        verify_validation(tmp_path, manifest, official)


def test_readiness_rejects_fp32_backbone_fallback_or_wrong_dataset_provenance():
    import copy
    from scripts.inventory_phase_a import verified_dsvt_fp16_execution
    spec = {"dataset_config_sha256": "pinned"}
    record = {"backbone_precision": "fp16", "completed_inference_frames": 3769,
              "dataset_config_sha256": "pinned",
              "backbone_execution": {
                  "vfe": {"dtype": "torch.float32", "cuda": True},
                  "head_input": {"dtype": "torch.float32", "cuda": True},
                  "backbone_3d": {"dtype": "torch.float16", "cuda": True},
                  "backbone_2d": {"dtype": "torch.float16", "cuda": True}}}
    assert verified_dsvt_fp16_execution(record, spec)
    fallback = copy.deepcopy(record)
    fallback["backbone_execution"]["backbone_3d"]["dtype"] = "torch.float32"
    assert not verified_dsvt_fp16_execution(fallback, spec)
    assert not verified_dsvt_fp16_execution({**record, "dataset_config_sha256": "different"}, spec)
    assert not verified_dsvt_fp16_execution({**record, "completed_inference_frames": 3750}, spec)
