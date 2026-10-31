"""The fixed-order DSVT encoder mean is exact-math, repeatable, and required by the top-level dispatcher."""
import json
from pathlib import Path
import pytest
import torch
from src.data.kitti_manifest import sha256
from src.pipeline import fixed_order_dsvt
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.fixed_order_dsvt import FixedOrderScatter, install, installed, stamp, study_harness_from_spec

SPECS = {s["id"]: s for s in CONFIGURATIONS}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def upstream():
    import pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe as vfe
    original = vfe.torch_scatter
    yield vfe
    vfe.torch_scatter = original


@cuda
def test_fixed_order_mean_matches_upstream_and_repeats_bitwise(upstream):
    import torch_scatter
    index = torch.randint(0, 5000, (60000,), device="cuda").unique(return_inverse=True)[1]
    src = torch.randn(60000, 3, device="cuda") * 40
    first, second = FixedOrderScatter.scatter_mean(src, index), FixedOrderScatter.scatter_mean(src, index)
    assert torch.equal(first, second)
    torch.testing.assert_close(first, torch_scatter.scatter_mean(src, index, dim=0), rtol=1e-5, atol=1e-4)
    exact = torch_scatter.scatter_mean(src.double(), index, dim=0)
    assert float((first - exact).abs().max()) < 1e-4


@cuda
def test_scatter_max_is_upstream(upstream):
    import torch_scatter
    index = torch.tensor([0, 1, 0, 2], device="cuda")
    src = torch.randn(4, 5, device="cuda")
    assert torch.equal(FixedOrderScatter.scatter_max(src, index, dim=0)[0], torch_scatter.scatter_max(src, index, dim=0)[0])


def test_unsupported_reduction_shape_is_rejected():
    with pytest.raises(ValueError):
        FixedOrderScatter.scatter_mean(torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.long), dim=1)


def test_install_swaps_only_the_dynamic_voxel_vfe(upstream):
    import pcdet.models.backbones_3d.vfe.dynamic_pillar_vfe as pillar
    before = pillar.torch_scatter
    install()
    assert installed() and upstream.torch_scatter is FixedOrderScatter and pillar.torch_scatter is before


def test_stamp_requires_the_installed_encoder(tmp_path, upstream):
    import torch_scatter
    record = tmp_path / "accuracy.json"
    record.write_text(json.dumps({"status": "passed"}))
    upstream.torch_scatter = torch_scatter
    with pytest.raises(RuntimeError):
        stamp(record)
    install()
    stamp(record)
    stamped = json.loads(record.read_text())
    assert stamped["dsvt_encoder_mean"] == fixed_order_dsvt.ENCODER_MEAN
    assert set(fixed_order_dsvt.SOURCES) <= set(stamped["implementation_sha256"])


def test_non_dsvt_cells_delegate_unchanged(monkeypatch):
    sentinel = type("H", (), {"wrapper": type("W", (), {"report": {}})()})()
    monkeypatch.setattr(fixed_order_dsvt, "order_free_harness_from_spec", lambda *args: sentinel)
    assert study_harness_from_spec(SPECS["second_kitti"], "fp8", "root", {}) is sentinel
    assert "dsvt_encoder_mean" not in sentinel.wrapper.report


def test_unstamped_dsvt_evidence_is_refused(monkeypatch, upstream):
    path = Path("experiments/phase_a_setup/2026-10-30-second-registration/inventory.json")
    if not path.exists():
        pytest.skip("Frozen inventory required")
    entry = next(e for e in json.loads(path.read_text())["configs"] if e["id"] == "dsvt_kitti")
    monkeypatch.setattr(fixed_order_dsvt, "order_free_harness_from_spec", lambda *args: pytest.fail("delegated"))
    with pytest.raises(ValueError):
        study_harness_from_spec(SPECS["dsvt_kitti"], "fp16", "root", entry["precision"]["fp16"])


def test_stamped_native_evidence_is_accepted(tmp_path):
    record = tmp_path / "accuracy.json"
    record.write_text(json.dumps({"status": "passed", "dsvt_encoder_mean": fixed_order_dsvt.ENCODER_MEAN}))
    assert fixed_order_dsvt.evidence_is_fixed({"source": str(record), "source_sha256": sha256(record)})


REGISTRATION = Path("experiments/phase_a_setup/2026-10-31-dsvt-fixed-order-registration/inventory.json")


def registered_dsvt():
    if not REGISTRATION.exists():
        pytest.skip("Frozen fixed-order registration required")
    inventory = json.loads(REGISTRATION.read_text())
    return inventory, next(e for e in inventory["configs"] if e["id"] == "dsvt_kitti")


def test_registered_inventory_is_complete_and_dsvt_is_fixed_order():
    inventory, entry = registered_dsvt()
    assert inventory["execution_validated_cells"] == 20 and not inventory["missing_complete_paths"]
    assert not inventory["phase_b_ready"] and inventory["phase_a_review"] == "pending"
    assert all(fixed_order_dsvt.evidence_is_fixed(entry["precision"][t]) for t in entry["precision"])
    assert {entry["precision"][t]["backend"] for t in ("fp16", "bf16")} == {"pytorch"}


@pytest.mark.parametrize("precision", ["fp16", "fp8", "int8", "fp4"])
def test_registered_lowered_dsvt_family_verifies(precision):
    from src.pipeline.lowered_kitti_backends import verified_lowered_kitti_family
    _, entry = registered_dsvt()
    identity = entry["precision"]["fp8"]["family"]
    verified_lowered_kitti_family(identity["path"], identity["sha256"], SPECS["dsvt_kitti"], precision)
