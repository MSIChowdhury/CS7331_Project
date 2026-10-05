"""Reject diagnostic role leakage and wrong compiler/calibration evidence."""
import json
from pathlib import Path
import pickle
import struct

import pytest

from scripts.diagnose_int8_calibration import diagnostic_ids
from src.data.kitti_manifest import sha256
from src.pipeline.int8_calibration import read_calibration_scales
from src.pipeline.nuscenes import PointPillarsNuScenes


def roles():
    train = [str(i) for i in range(150)]
    return {"roles": {"controller_train": train, "calibration": train[:100],
                     "controller_validation": ["validation"], "controller_test": ["test"],
                     "full_validation": ["validation", "test"]}}


def test_diagnostic_selection_is_disjoint_and_independent_of_input_order():
    manifest = roles()
    selected = diagnostic_ids(manifest)
    assert len(selected) == len(set(selected)) == 32
    assert not set(selected) & set(manifest["roles"]["calibration"])
    manifest["roles"]["controller_train"].reverse()
    assert diagnostic_ids(manifest) == selected


@pytest.mark.parametrize("role", ["controller_validation", "controller_test", "full_validation"])
def test_diagnosis_rejects_any_heldout_training_overlap(role):
    manifest = roles()
    manifest["roles"][role].append("149")
    with pytest.raises(ValueError, match="disjoint"):
        diagnostic_ids(manifest)


def test_training_loader_rejects_heldout_and_returns_no_labels(tmp_path):
    class Reader:
        def get_lidar_with_sweeps(self, index, max_sweeps):
            assert self.infos[index]["token"] == "training"
            assert max_sweeps == 10
            return "points-only"
    info = tmp_path / "train.pkl"
    info.write_bytes(pickle.dumps([{"token": "training", "gt_boxes": "excluded"}]))
    wrapper = object.__new__(PointPillarsNuScenes)
    wrapper.dataset = Reader()
    wrapper.dataset.infos = [{"token": "validation"}]
    wrapper.manifest = {"roles": {"controller_train": ["training", "leak"],
                                 "controller_validation": ["leak"]},
                        "infos": {"train": {"path": str(info), "sha256": sha256(info)}}}
    assert set(wrapper.load_training_frame("training")) == {"points", "frame_id", "metadata"}
    assert wrapper.dataset.infos == [{"token": "validation"}]
    for token in ("validation", "leak"):
        with pytest.raises(ValueError, match="disjoint"):
            wrapper.load_training_frame(token)


def test_calibration_cache_rejects_invalid_scales(tmp_path):
    cache = tmp_path / "calibration.cache"
    cache.write_text("TRT-100900-MinMaxCalibration\ninput: " + struct.pack(">f", .25).hex() + "\n")
    assert read_calibration_scales(cache) == {"input": .25}
    cache.write_text("TRT-100900-MinMaxCalibration\ninput: " + struct.pack(">f", -1).hex() + "\n")
    with pytest.raises(ValueError, match="Invalid calibration scale"):
        read_calibration_scales(cache)


def test_sparse_runtime_requires_explicit_compatible_compiler(monkeypatch):
    from src.pipeline.blackwell_runtime import nvrtc_identity
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    with pytest.raises(ValueError, match="audited CUDA 12.8"):
        nvrtc_identity()


def test_sparse_audit_aligns_coordinates_and_rejects_changed_sets():
    import torch
    from src.pipeline.sparse_int8 import aligned_features
    indices = torch.tensor([[0, 1, 2, 3], [0, 2, 2, 3], [0, 3, 2, 3]])
    values = torch.tensor([[10.], [20.], [30.]])
    shuffled = indices[torch.tensor([2, 0, 1])]
    assert torch.equal(aligned_features(indices, values, shuffled, [4, 4, 4], 1), values[[2, 0, 1]])
    shuffled[0, 1] = 0
    with pytest.raises(ValueError, match="coordinate sets"):
        aligned_features(indices, values, shuffled, [4, 4, 4], 1)
