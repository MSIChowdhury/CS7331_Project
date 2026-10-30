"""Protect active PointPillars family routing and frozen identity."""
import json
from pathlib import Path
import pytest
from src.data.kitti_manifest import sha256
from src.pipeline.active_backends import active_harness_from_spec, verified_pointpillars_family
from src.pipeline.configurations import CONFIGURATIONS

REGISTRATION = Path("experiments/phase_a_setup/2026-10-29-pointpillars-family-registration")
SPECS = {s["id"]: s for s in CONFIGURATIONS}
FAMILIES = [("pointpillars_kitti", "visible_pointpillars", "bf16"),
            ("pointpillars_kitti", "pointpillars_gemm", "int8"),
            ("pointpillars_nuscenes", "visible_pointpillars", "fp8"),
            ("pointpillars_nuscenes", "pointpillars_gemm", "int8")]


def family_path(config, family):
    path = REGISTRATION / (config + "-" + family) / "family.json"
    if not path.exists():
        pytest.skip("Frozen real family registration required")
    return path


def test_non_pointpillars_cells_keep_the_frozen_dispatcher(monkeypatch):
    sentinel = object()
    observed = []
    monkeypatch.setattr("src.pipeline.active_backends.study_harness_from_spec",
                        lambda *args: observed.append(args) or sentinel)
    evidence = {"status": "passed", "family": {"path": "family", "sha256": "identity"}}
    assert active_harness_from_spec(SPECS["second_kitti"], "int8", "root", evidence) is sentinel
    assert active_harness_from_spec(SPECS["pointpillars_kitti"], "fp16", "root", {}) is sentinel
    assert len(observed) == 2


def test_pointpillars_family_dispatch_uses_the_registered_factory(monkeypatch):
    observed = []
    monkeypatch.setattr("src.pipeline.active_backends.verified_pointpillars_family",
        lambda *args: ({"factory": "pointpillars_gemm_from_setup",
                        "evidence": {"setup": {"path": "frozen-setup"}}}, {}))
    def factory(setup, precision):
        observed.append((setup, precision))
        return type("Wrapper", (), {"report": {}, "model": object()})()
    monkeypatch.setattr("src.pipeline.pointpillars_gemm_backend.pointpillars_gemm_from_setup", factory)
    evidence = {"status": "passed", "family": {"path": "family", "sha256": "identity"}}
    harness = active_harness_from_spec(SPECS["pointpillars_kitti"], "int8", "root", evidence)
    assert observed == [("frozen-setup", "int8")]
    assert harness.wrapper.report["registered_family_sha256"] == "identity"
    assert harness.backend == "TRT-blocks/GEMM-deblocks"


def test_unvalidated_family_cell_is_rejected():
    with pytest.raises(ValueError):
        active_harness_from_spec(SPECS["pointpillars_kitti"], "fp16", "root",
                                 {"status": "blocked", "family": {"path": "x", "sha256": "y"}})


@pytest.mark.parametrize("config,family,precision", FAMILIES)
def test_real_registrations_verify(config, family, precision):
    path = family_path(config, family)
    verified_pointpillars_family(path, sha256(path), SPECS[config], precision)


@pytest.mark.parametrize("corruption", ["heldout_calibration", "checkpoint", "factory", "dataset", "unsupported_tier",
                                        "count", "fallback", "missing_proof", "tiers", "manifest"])
def test_forged_registration_cannot_bypass_frozen_identity(tmp_path, corruption):
    path = family_path("pointpillars_kitti", "pointpillars_gemm")
    record = json.loads(path.read_text())
    spec, precision = SPECS["pointpillars_kitti"], "int8"
    if corruption == "heldout_calibration":
        manifest = json.loads(Path(record["manifest_path"]).read_text())
        record["calibration_ids"][0] = manifest["roles"]["full_validation"][0]
    elif corruption == "checkpoint":
        record["checkpoint_sha256"] = "wrong-checkpoint"
    elif corruption == "factory":
        record["factory"] = "visible_pointpillars_from_setup"
    elif corruption == "dataset":
        spec = SPECS["pointpillars_nuscenes"]
    elif corruption == "unsupported_tier":
        precision = "fp4"
    elif corruption == "count":
        record["weighted_operators_per_tier"] = 18
    elif corruption == "fallback":
        record["weighted_fallbacks"] = ["deblocks.0.0"]
    elif corruption == "missing_proof":
        record["evidence"].pop("proof_int8")
    elif corruption == "tiers":
        record["precisions"].append("fp4")
    elif corruption == "manifest":
        record["manifest_sha256"] = "wrong-manifest"
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verified_pointpillars_family(forged, sha256(forged), spec, precision)


def test_stale_registration_hash_is_rejected(tmp_path):
    path = family_path("pointpillars_kitti", "visible_pointpillars")
    with pytest.raises(ValueError):
        verified_pointpillars_family(path, "0" * 64, SPECS["pointpillars_kitti"], "fp16")
