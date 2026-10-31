"""Protect lowered-family routing and frozen identity; other cells keep the frozen dispatcher."""
import json
from pathlib import Path
import pytest
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_backends import lowered_harness_from_spec, verified_lowered_family

REGISTRATION = Path("experiments/phase_a_setup/2026-10-30-pp-fp4-registration")
SPECS = {s["id"]: s for s in CONFIGURATIONS}


def family_path(config):
    path = REGISTRATION / (config + "-lowered_family") / "family.json"
    if not path.exists():
        pytest.skip("Frozen real lowered registration required")
    return path


@pytest.mark.parametrize("config", ["pointpillars_kitti", "pointpillars_nuscenes"])
@pytest.mark.parametrize("precision", ["fp16", "fp4"])
def test_real_lowered_registrations_verify(config, precision):
    path = family_path(config)
    verified_lowered_family(path, sha256(path), SPECS[config], precision)


def test_registered_inventory_routes_fp4_to_lowered_family():
    path = REGISTRATION / "inventory.json"
    if not path.exists():
        pytest.skip("Frozen real lowered registration required")
    inventory = json.loads(path.read_text())
    assert inventory["execution_validated_cells"] == 14 and len(inventory["missing_complete_paths"]) == 6
    for entry in inventory["configs"]:
        if entry["pipeline"] == "pointpillars":
            cell = entry["precision"]["fp4"]
            assert cell["backend"] == "lowered-GEMM/matched-FP16-FP4"
            assert cell["matched_fp16"]["family"] == cell["family"]
            # The non-FP4 cells keep their earlier registered families.
            assert all(entry["precision"][t]["family"] != cell["family"] for t in ("fp16", "bf16", "fp8", "int8"))


def test_non_lowered_cells_keep_the_frozen_dispatcher(monkeypatch):
    sentinel, observed = object(), []
    monkeypatch.setattr("src.pipeline.lowered_backends.active_harness_from_spec",
                        lambda *args: observed.append(args) or sentinel)
    assert lowered_harness_from_spec(SPECS["second_kitti"], "fp16", "root", {}) is sentinel
    w1 = Path("experiments/phase_a_setup/2026-10-29-pointpillars-family-registration/"
              "pointpillars_kitti-pointpillars_gemm/family.json")
    if w1.exists():
        evidence = {"status": "passed", "family": {"path": str(w1), "sha256": sha256(w1)}}
        assert lowered_harness_from_spec(SPECS["pointpillars_kitti"], "int8", "root", evidence) is sentinel
    assert len(observed) == (2 if w1.exists() else 1)


def test_unvalidated_lowered_cell_is_rejected():
    path = family_path("pointpillars_kitti")
    with pytest.raises(ValueError):
        lowered_harness_from_spec(SPECS["pointpillars_kitti"], "fp4", "root",
                                  {"status": "blocked", "family": {"path": str(path), "sha256": sha256(path)}})


@pytest.mark.parametrize("corruption", ["heldout_calibration", "checkpoint", "kind", "dataset", "unsupported_tier",
                                        "count", "fallback", "missing_proof", "tiers", "manifest"])
def test_forged_lowered_registration_cannot_bypass_frozen_identity(tmp_path, corruption):
    path = family_path("pointpillars_kitti")
    record = json.loads(path.read_text())
    spec, precision = SPECS["pointpillars_kitti"], "fp4"
    if corruption == "heldout_calibration":
        manifest = json.loads(Path(record["manifest_path"]).read_text())
        record["calibration_ids"][0] = manifest["roles"]["full_validation"][0]
    elif corruption == "checkpoint":
        record["checkpoint_sha256"] = "wrong-checkpoint"
    elif corruption == "kind":
        record["kind"] = "registered_pointpillars_matched_family"
    elif corruption == "dataset":
        spec = SPECS["pointpillars_nuscenes"]
    elif corruption == "unsupported_tier":
        precision = "int8"
    elif corruption == "count":
        record["weighted_operators_per_tier"] = 18
    elif corruption == "fallback":
        record["weighted_fallbacks"] = ["backbone_2d.blocks.0.1"]
    elif corruption == "missing_proof":
        del record["evidence"]["proof_fp4"]
    elif corruption == "tiers":
        record["precisions"] = ["fp16", "bf16", "fp4"]
    else:
        record["manifest_sha256"] = "0" * 64
    forged = tmp_path / "family.json"
    forged.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verified_lowered_family(forged, sha256(forged), spec, precision)
