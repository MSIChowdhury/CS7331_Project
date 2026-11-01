"""Explicit native DSVT attention matches nn.MultiheadAttention and is required by the dispatcher."""
import json
from pathlib import Path
import pytest
import torch
from src.pipeline import native_dsvt
from src.pipeline.active_dispatch import native_dsvt_cell, study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS

SPECS = {s["id"]: s for s in CONFIGURATIONS}


@pytest.fixture(autouse=True)
def restored():
    yield
    native_dsvt.uninstall()


def test_projected_attention_matches_multihead_attention():
    torch.manual_seed(0)
    mha = torch.nn.MultiheadAttention(32, 8, batch_first=True).eval()
    attention = native_dsvt.ProjectedAttention(mha, "bmq_native_fp32:a")
    query, value = torch.randn(3, 6, 32), torch.randn(3, 6, 32)
    mask = torch.zeros(3, 6, dtype=torch.bool)
    mask[:, -2:] = True
    with torch.no_grad():
        expected = mha(query, query, value, mask)[0]
        actual = attention(query, query, value, mask)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("change", [{"batch_first": False}, {"bias": False}, {"dropout": 0.1}])
def test_unsupported_attention_is_rejected(change):
    with pytest.raises(ValueError):
        native_dsvt.ProjectedAttention(torch.nn.MultiheadAttention(16, 4, **{"batch_first": True, **change}), "x")


def test_stamp_requires_the_installed_path(tmp_path):
    record = tmp_path / "accuracy.json"
    record.write_text(json.dumps({"status": "passed"}))
    with pytest.raises(RuntimeError):
        native_dsvt.stamp(record)


def test_only_native_dsvt_fp16_bf16_cells_take_the_native_route():
    assert native_dsvt_cell(SPECS["dsvt_kitti"], "fp16", {"status": "passed"})
    assert not native_dsvt_cell(SPECS["dsvt_kitti"], "fp8", {"family": {}})
    assert not native_dsvt_cell(SPECS["second_kitti"], "fp16", {})


def test_unstamped_native_dsvt_evidence_is_refused():
    path = Path("experiments/phase_a_setup/2026-10-31-dsvt-fixed-order-registration/inventory.json")
    if not path.exists():
        pytest.skip("Frozen fixed-order registration required")
    entry = next(e for e in json.loads(path.read_text())["configs"] if e["id"] == "dsvt_kitti")
    with pytest.raises(ValueError):
        study_harness_from_spec(SPECS["dsvt_kitti"], "bf16", "root", entry["precision"]["bf16"])
    assert not native_dsvt.installed()
