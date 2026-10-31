"""Protect lowered KITTI raw-frame routing and frozen identity; other cells keep the earlier dispatchers."""
import json
from pathlib import Path
import pytest
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_kitti_backends import lowered_kitti_harness_from_spec, verified_lowered_kitti_family

REGISTRATION = Path("experiments/phase_a_setup/2026-10-30-second-registration")
SPECS = {s["id"]: s for s in CONFIGURATIONS}


def family_path():
    path = REGISTRATION / "second_kitti-lowered_family" / "family.json"
    if not path.exists():
        pytest.skip("Frozen real SECOND lowered registration required")
    return path


@pytest.mark.parametrize("precision", ["fp16", "bf16", "fp8", "fp4"])
def test_real_second_registration_verifies(precision):
    path = family_path()
    verified_lowered_kitti_family(path, sha256(path), SPECS["second_kitti"], precision)


def test_registered_inventory_routes_new_second_tiers_to_lowered_family():
    path = REGISTRATION / "inventory.json"
    if not path.exists():
        pytest.skip("Frozen real SECOND lowered registration required")
    inventory = json.loads(path.read_text())
    assert inventory["execution_validated_cells"] == 17
    assert {(m["configuration"], m["precision"]) for m in inventory["missing_complete_paths"]} == {
        ("dsvt_kitti", "fp8"), ("dsvt_kitti", "int8"), ("dsvt_kitti", "fp4")}
    entry = next(e for e in inventory["configs"] if e["id"] == "second_kitti")
    lowered = entry["precision"]["fp4"]["family"]
    for tier in ("bf16", "fp8", "fp4"):
        assert entry["precision"][tier]["family"] == lowered == entry["precision"][tier]["matched_fp16"]["family"]
    # The earlier spconv FP16/INT8 cells keep their own registered family.
    assert entry["precision"]["fp16"]["family"] != lowered and entry["precision"]["int8"]["family"] != lowered


def test_other_cells_keep_the_earlier_dispatchers(monkeypatch):
    sentinel, observed = object(), []
    monkeypatch.setattr("src.pipeline.lowered_kitti_backends.lowered_harness_from_spec",
                        lambda *args: observed.append(args) or sentinel)
    assert lowered_kitti_harness_from_spec(SPECS["pointpillars_kitti"], "fp4", "root", {}) is sentinel
    assert lowered_kitti_harness_from_spec(SPECS["second_kitti"], "int8", "root", {}) is sentinel
    assert len(observed) == 2


def test_unvalidated_lowered_cell_is_rejected():
    path = family_path()
    with pytest.raises(ValueError):
        lowered_kitti_harness_from_spec(SPECS["second_kitti"], "fp4", "root",
                                        {"status": "blocked", "family": {"path": str(path), "sha256": sha256(path)}})


@pytest.mark.parametrize("corruption", ["heldout_calibration", "checkpoint", "kind", "configuration",
                                        "unsupported_tier", "count", "fallback", "missing_proof", "tiers", "manifest"])
def test_forged_registration_cannot_bypass_frozen_identity(tmp_path, corruption):
    record = json.loads(family_path().read_text())
    spec, precision = SPECS["second_kitti"], "fp4"
    if corruption == "heldout_calibration":
        manifest = json.loads(Path(record["manifest_path"]).read_text())
        record["calibration_ids"][0] = manifest["roles"]["full_validation"][0]
    elif corruption == "checkpoint":
        record["checkpoint_sha256"] = "wrong-checkpoint"
    elif corruption == "kind":
        record["kind"] = "registered_pointpillars_matched_family"
    elif corruption == "configuration":
        spec = SPECS["dsvt_kitti"]
    elif corruption == "unsupported_tier":
        precision = "int8"
    elif corruption == "count":
        record["weighted_operators_per_tier"] = 25
    elif corruption == "fallback":
        record["weighted_fallbacks"] = ["backbone_3d.conv_input.0"]
    elif corruption == "missing_proof":
        del record["evidence"]["proof_bf16"]
    elif corruption == "tiers":
        record["precisions"] = ["fp16", "fp8", "fp4"]
    else:
        record["manifest_sha256"] = "0" * 64
    forged = tmp_path / "family.json"
    forged.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verified_lowered_kitti_family(forged, sha256(forged), spec, precision)
