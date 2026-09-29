"""Readiness must reject corrupted or overlapping pilot inputs."""
import hashlib
from scripts.check_phase_a import command, verify_manifest

def fixture(tmp_path):
    (tmp_path/"frame.bin").write_bytes(b"frame")
    (tmp_path/"model.pth").write_bytes(b"model")
    manifest = {"evaluation_ids": ["1"], "calibration_ids": ["2"],
                "files": [{"path": "frame.bin", "sha256": hashlib.sha256(b"frame").hexdigest()}],
                "checkpoint": {"sha256": hashlib.sha256(b"model").hexdigest()}}
    return manifest

def test_readiness_rejects_corruption(tmp_path):
    manifest = fixture(tmp_path)
    assert verify_manifest(manifest, tmp_path, tmp_path/"model.pth")["status"] == "passed"
    (tmp_path/"frame.bin").write_bytes(b"changed")
    assert verify_manifest(manifest, tmp_path, tmp_path/"model.pth")["status"] == "blocked"

def test_readiness_rejects_overlap_and_missing_checkpoint(tmp_path):
    manifest = fixture(tmp_path)
    manifest["calibration_ids"] = ["1"]
    report = verify_manifest(manifest, tmp_path, tmp_path/"missing.pth")
    assert report["status"] == "blocked"
    assert len(report["errors"]) == 2

def test_command_failure_does_not_look_like_success():
    result = command(["/definitely-missing-bmq-command"])
    assert result["status"] == "blocked"
