"""Verify exactly the measured nuScenes dependencies, not unrelated frames."""
import hashlib
from types import SimpleNamespace

import pytest

from scripts.run_phase_b import verify_nuscenes_job_inputs


def fixture(tmp_path):
    paths = ["samples/frame.bin"] + [f"sweeps/{i}.bin" for i in range(9)]
    records = []
    for i, name in enumerate(paths):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = bytes([i]) * 4
        path.write_bytes(data)
        records.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    info = {"token": "test-token", "lidar_path": paths[0],
            "sweeps": [{"lidar_path": name} for name in paths[1:]]}
    wrapper = SimpleNamespace(dataset=SimpleNamespace(infos=[info]), indices={"test-token": 0})
    manifest = {"root": str(tmp_path), "files": records, "tables": [],
                "roles": {"sweep": ["test-token", "other-token"]}}
    return wrapper, manifest, paths


def test_exact_ten_sweep_inputs_are_verified(tmp_path):
    wrapper, manifest, _ = fixture(tmp_path)
    # An unrelated missing input must not block this shard.
    manifest["files"].append({"path": "samples/unrelated.bin", "bytes": 4, "sha256": "unused"})
    result = verify_nuscenes_job_inputs(wrapper, manifest, ["test-token"])
    assert result["status"] == "passed"
    assert result["lidar_dependency_count"] == 10


def test_corruption_of_any_used_sweep_blocks_shard(tmp_path):
    wrapper, manifest, paths = fixture(tmp_path)
    (tmp_path / paths[-1]).write_bytes(b"bad!")
    with pytest.raises(ValueError, match="changed"):
        verify_nuscenes_job_inputs(wrapper, manifest, ["test-token"])


def test_missing_manifest_dependency_and_wrong_native_token_block_shard(tmp_path):
    wrapper, manifest, _ = fixture(tmp_path)
    manifest["files"].pop()
    with pytest.raises(ValueError, match="dependencies"):
        verify_nuscenes_job_inputs(wrapper, manifest, ["test-token"])
    wrapper.dataset.infos[0]["token"] = "wrong-token"
    with pytest.raises(ValueError, match="identity"):
        verify_nuscenes_job_inputs(wrapper, manifest, ["test-token"])


def test_tokens_outside_frozen_sweep_are_rejected(tmp_path):
    wrapper, manifest, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="frozen sweep"):
        verify_nuscenes_job_inputs(wrapper, manifest, ["training-token"])
