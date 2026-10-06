"""Protect factory routing and frozen calibration/accuracy/backend identity."""
import copy
import json
from pathlib import Path
import pytest
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.stage_harness import StageHarness
from src.pipeline.study_backends import study_harness_from_spec, verified_second_family


FAMILY = Path("experiments/phase_a_setup/2026-10-05-second-registered-family/family.json")
MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
SPEC = next(item for item in CONFIGURATIONS if item["id"] == "second_kitti")


def test_legacy_dispatch_keeps_existing_factory(monkeypatch):
    sentinel = object()
    observed = []
    def legacy(cls, spec, precision, root, evidence):
        observed.append((spec, precision, root, evidence))
        return sentinel
    monkeypatch.setattr(StageHarness, "from_spec", classmethod(legacy))
    assert study_harness_from_spec({"id": "legacy"}, "fp16", "root", {}) is sentinel
    assert observed == [({"id": "legacy"}, "fp16", "root", {})]


def test_new_family_dispatch_uses_the_actual_matched_wrapper(monkeypatch):
    sentinel = object()
    observed = []
    monkeypatch.setattr("src.pipeline.study_backends.verified_second_family",
                        lambda *args: ({"evidence": {"setup": {"path": "frozen-setup"}}}, {}))
    def matched(root, precision, setup):
        observed.append((root, precision, setup))
        return type("Wrapper", (), {"report": {}, "model": sentinel})()
    monkeypatch.setattr("src.pipeline.second_matched_backend.SecondMatchedGemmBackend", matched)
    evidence = {"status": "passed", "family": {"path": "family", "sha256": "identity"},
                "data_manifest": "manifest"}
    harness = study_harness_from_spec(SPEC, "int8", "root", evidence)
    assert observed == [("root", "int8", "frozen-setup")]
    assert harness.wrapper.report["registered_family_sha256"] == "identity"
    assert harness.model is sentinel
    assert harness.backend == "spconv/TRT-blocks/GEMM-deblocks"


@pytest.mark.parametrize("corruption", ["heldout_calibration", "checkpoint", "factory", "manifest", "unsupported_tier", "count", "fallback", "missing_evidence", "tiers"])
def test_forged_registration_metadata_cannot_bypass_frozen_identity(tmp_path, corruption):
    if not FAMILY.exists():
        pytest.skip("Frozen real family evidence required")
    record = json.loads(FAMILY.read_text())
    precision = "fp16"
    if corruption == "heldout_calibration":
        manifest = json.loads(MANIFEST.read_text())
        record["calibration_ids"][0] = manifest["roles"]["full_validation"][0]
    elif corruption == "checkpoint":
        record["checkpoint_sha256"] = "wrong-checkpoint"
    elif corruption == "factory":
        record["factory"] = "SecondGemmBackend"
    elif corruption == "manifest":
        record["manifest_sha256"] = "wrong-manifest"
    elif corruption == "unsupported_tier":
        precision = "int4"
    elif corruption == "count":
        record["weighted_operators_per_tier"] = 25
    elif corruption == "fallback":
        record["weighted_fallbacks"] = ["deblocks.1.0"]
    elif corruption == "missing_evidence":
        record["evidence"].pop("accuracy")
    elif corruption == "tiers":
        record["precisions"].append("int4")
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verified_second_family(path, sha256(path), SPEC, MANIFEST, precision)


def test_stale_registration_hash_is_rejected_before_loading(tmp_path):
    path = tmp_path / "family.json"
    path.write_text("{}")
    original = sha256(path)
    path.write_text('{"phase_b_ready": true}')
    with pytest.raises(ValueError, match="evidence changed"):
        verified_second_family(path, original, SPEC, MANIFEST, "int8")
