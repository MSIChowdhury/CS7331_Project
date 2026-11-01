"""The A5 package reads native-protocol accuracy, matches each cell to its family FP16 and never opens Phase B."""
import json
from pathlib import Path
import pytest
from scripts import build_a5_package

PACKAGE = Path("experiments/phase_a_setup/2026-11-01-a5-package/package.json")
NATIVE = Path("experiments/phase_a_setup/2026-10-31-native-dsvt/accuracy-fp16/accuracy.json")


def test_latency_rows_resolve_matched_baselines():
    if not build_a5_package.LATENCY.exists():
        pytest.skip("W6 latency diagnostic required")
    rows = build_a5_package.latency()
    assert build_a5_package.matched_latency(rows, "dsvt_kitti", "int8") == 47.4
    assert build_a5_package.matched_latency(rows, "pointpillars_kitti", "int8") == 7.1
    assert build_a5_package.matched_latency(rows, "pointpillars_kitti", "bf16") == rows[("pointpillars_kitti", "fp16")]


def test_native_accuracy_uses_strict_r11_moderate_only():
    if not NATIVE.exists():
        pytest.skip("Native DSVT accuracy required")
    sha = json.loads(Path("experiments/phase_a_setup/2026-10-31-w6-contract-audit/contract.json").read_text())
    cell = next(c for c in sha["cells"] if (c["configuration"], c["precision"]) == ("dsvt_kitti", "fp16"))
    values, frames = build_a5_package.metrics(str(NATIVE), cell["accuracy_evidence"]["sha256"], "fp16", "kitti")
    assert frames == 3769 and values == {"Car": 77.2215, "Pedestrian": 57.6865, "Cyclist": 67.692}


def test_package_keeps_phase_b_closed():
    if not PACKAGE.exists():
        pytest.skip("A5 package required")
    package = json.loads(PACKAGE.read_text())
    assert not package["phase_b_ready"] and package["a5"] == "pending" and len(package["cells"]) == 20
    assert all(c["blockers"] for c in package["cells"])
    assert all(c["delta_vs_matched_fp16"] == {k: 0 for k in c["accuracy"]}
               for c in package["cells"] if c["precision"] == "fp16")
