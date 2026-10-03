"""Reject dataset leakage, corruption, unsafe paths and false precision evidence."""
import hashlib
import pytest
from src.data.kitti_manifest import select_roles, validate_roles, verify_files
from scripts.check_backbone_precision import convolution_coverage


def test_frozen_roles_are_disjoint_and_exclude_pilot():
    train = [f"{i:06d}" for i in range(1000)]
    val = [f"{i:06d}" for i in range(1000, 2000)]
    pilot = {"calibration_ids": train[:50], "evaluation_ids": val[:50]}
    roles = select_roles(train, val, pilot)
    assert roles == select_roles(train, val, pilot)
    assert len(roles["sweep"]) == 200 and len(roles["controller_test"]) == 500
    contaminated = {**roles, "calibration": [roles["controller_test"][0]]}
    with pytest.raises(ValueError, match="Wrong official split"):
        validate_roles(contaminated, train, val, pilot)
    leaked = {**roles, "controller_validation": [roles["controller_test"][0]]}
    with pytest.raises(ValueError, match="overlap"):
        validate_roles(leaked, train, val, pilot)
    with pytest.raises(ValueError, match="Invalid official"):
        select_roles(train, train, pilot)


def test_manifest_rejects_corruption_missing_and_unsafe_paths(tmp_path):
    data = b"verified"
    (tmp_path / "frame.bin").write_bytes(data)
    item = {"path": "frame.bin", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert verify_files(tmp_path, [item])["status"] == "passed"
    (tmp_path / "frame.bin").write_bytes(b"corrupt!")
    assert verify_files(tmp_path, [item])["status"] == "blocked"
    assert verify_files(tmp_path, [{**item, "path": "../frame.bin"}])["status"] == "blocked"
    assert verify_files(tmp_path, [{**item, "path": "missing.bin"}])["status"] == "blocked"
    assert verify_files(tmp_path, [item, item])["error_count"] >= 2


def test_fp32_fallback_is_not_bf16_evidence():
    details = {"Layers": [
        {"Name": "fallback", "LayerType": "Convolution", "Inputs": [{"Format/Datatype": "Float"}]},
        {"Name": "native", "LayerType": "correlation", "Inputs": [{"Format/Datatype": "BFloat16"}]},
        {"Name": "conversion", "LayerType": "Reformat", "Inputs": [{"Format/Datatype": "BFloat16"}]},
    ]}
    coverage = convolution_coverage(details)
    assert coverage["convolution_layers"] == 2
    assert coverage["bf16_layers"] == ["native"]
    assert coverage["fallback_layers"] == ["fallback"]

def test_pinned_artifact_rejects_unverified_and_changed_weights(tmp_path):
    from src.pipeline.configurations import check_artifact
    p = tmp_path / "weights.pth"
    p.write_bytes(b"official")
    expected = hashlib.sha256(b"official").hexdigest()
    assert check_artifact(p, expected)["status"] == "passed"
    assert check_artifact(p, None)["status"] == "blocked"
    p.write_bytes(b"random")
    assert check_artifact(p, expected)["status"] == "blocked"


def test_empty_manifest_is_blocked():
    assert verify_files(".", [])["status"] == "blocked"


def test_accuracy_parser_keeps_strict_r11_separate_from_r40_and_loose_iou():
    from scripts.evaluate_kitti_baseline import strict_r11_3d
    native = ("Car AP@0.70, 0.70, 0.70:\n3d   AP:80.0000, 77.2800, 70.0000\n"
              "Car AP_R40@0.70, 0.70, 0.70:\n3d   AP:85.0000, 82.0000, 75.0000\n"
              "Car AP@0.70, 0.50, 0.50:\n3d   AP:99.0000, 98.0000, 97.0000\n")
    assert strict_r11_3d(native, "Car")["moderate"] == 77.28
    with pytest.raises(ValueError, match="Missing strict"):
        strict_r11_3d(native.replace("Car AP@", "Car AP_R40@"), "Car")


def test_precision_inventory_rejects_changed_engine_and_wrong_config(tmp_path):
    import json
    from scripts.inventory_phase_a import precision_evidence
    from src.pipeline.configurations import CONFIGURATIONS, OPENPCDET_COMMIT, DATASET_CONFIG_HASHES
    spec = CONFIGURATIONS[0]
    (tmp_path / "cache").mkdir()
    engine = tmp_path / "cache" / "backbone_bf16.engine"
    engine.write_bytes(b"built")
    inspector = tmp_path / "layers_bf16.json"
    inspector.write_text(json.dumps({"Layers": [{"LayerType": "correlation", "Name": str(i),
                           "Inputs": [{"Format/Datatype": "BFloat16"}]} for i in range(16)]}))
    record = {"pipeline": spec["pipeline"], "dataset": spec["dataset"],
              "checkpoint_sha256": spec["checkpoint_sha256"],
              "config_sha256": spec["config_sha256"],
              "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
              "openpcdet_commit": OPENPCDET_COMMIT, "requested_precision": "bf16",
              "engine_sha256": hashlib.sha256(b"built").hexdigest(),
              "inspector_sha256": hashlib.sha256(inspector.read_bytes()).hexdigest(),
              "status": "passed", "execution": {"finite": True, "finite_predictions": True},
              "coverage": {"native_convolution_layers": 16, "convolution_layers": 16}}
    path = tmp_path / "precision.json"
    path.write_text(json.dumps(record))
    assert precision_evidence(path, spec)["status"] == "passed"
    engine.write_bytes(b"changed")
    assert precision_evidence(path, spec)["status"] == "blocked"
    record["config_sha256"] = "unknown"
    path.write_text(json.dumps(record))
    assert precision_evidence(path, spec)["status"] == "blocked"


def test_native_kitti_prediction_conversion_accepts_tensor_image_metadata():
    import numpy as np
    import torch
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    class Calibration:
        def lidar_to_rect(self, points):
            return points
        def rect_to_img(self, points):
            return points[:, :2], np.ones(len(points))
    prediction = {"pred_boxes": torch.tensor([[10., 0., 0., 4., 2., 1.5, 0.]]),
                  "pred_scores": torch.tensor([.9]), "pred_labels": torch.tensor([1])}
    metadata = {"frame_id": ["000001"], "calib": [Calibration()],
                "image_shape": torch.tensor([[375, 1242]], dtype=torch.int32)}
    annotations = KittiDataset.generate_prediction_dicts(metadata, [prediction], ["Car"])
    assert annotations[0]["frame_id"] == "000001"
    assert annotations[0]["bbox"].shape == (1, 4)
    assert annotations[0]["name"].tolist() == ["Car"]


def test_native_gpu_kitti_iou_geometry():
    import numpy as np
    import torch
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("native KITTI GPU evaluator requires CUDA")
    from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou import rotate_iou_gpu_eval
    boxes = np.array([[0, 0, 4, 2, 0], [100, 0, 4, 2, 0]], dtype=np.float32)
    queries = np.array([[0, 0, 4, 2, 0], [2, 0, 4, 2, 0],
                        [0, 0, 4, 2, np.pi / 2]], dtype=np.float32)
    np.testing.assert_allclose(rotate_iou_gpu_eval(boxes, queries),
                               [[1, 1/3, 1/3], [0, 0, 0]], atol=1e-5)
