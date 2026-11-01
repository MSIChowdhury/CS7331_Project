"""The active planner adds each family's matched FP16 baseline (D1) and pins the Docker image per job."""
import json
from pathlib import Path
import pytest
from scripts import run_active_study

INVENTORY = Path("experiments/phase_a_setup/2026-10-31-dsvt-fixed-order-registration/inventory.json")


def inventory():
    if not INVENTORY.exists():
        pytest.skip("Frozen 20-cell inventory required")
    return json.loads(INVENTORY.read_text())


def test_six_matched_baselines_beyond_the_fp16_cells():
    entries = {e["id"]: e for e in inventory()["configs"]}
    counts = {k: len(run_active_study.matched_baselines(e)) for k, e in entries.items()}
    assert counts == {"pointpillars_kitti": 2, "pointpillars_nuscenes": 2, "second_kitti": 1, "dsvt_kitti": 1}
    second = run_active_study.matched_baselines(entries["second_kitti"])[0]
    assert second["for"] == ["bf16", "fp8", "fp4"]


def test_second_spconv_cells_are_pinned_to_the_nvrtc_image():
    entry = next(e for e in inventory()["configs"] if e["id"] == "second_kitti")
    assert run_active_study._image(entry["precision"]["int8"]) == "bmq:sparse-int8"
    assert run_active_study._image(entry["precision"]["fp8"]) == "bmq:latest"


def test_matched_baseline_evidence_has_the_cell_shape():
    entry = next(e for e in inventory()["configs"] if e["id"] == "dsvt_kitti")
    evidence = run_active_study.baseline_evidence(run_active_study.matched_baselines(entry)[0])
    family = entry["precision"]["fp8"]["family"]
    assert evidence == {"status": "passed", "family": family, "source": family["path"], "source_sha256": family["sha256"]}
