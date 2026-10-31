"""Lowered matched families (W3): frozen-setup factory refuses changed evidence; coverage is complete."""
import json
from pathlib import Path
import pytest
import torch
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_family import lowered_family_from_setup, lowered_wrapper
from src.pipeline.matrix_lowering import MatrixOp, lowered_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
KITTI_SETUP = Path("experiments/phase_a_setup/2026-10-30-pp-kitti-lowered-family/setup.json")
needs_setup = pytest.mark.skipif(not KITTI_SETUP.exists(), reason="Frozen W3 KITTI setup required")


def tampered(tmp_path, change):
    record = json.loads(KITTI_SETUP.read_text())
    change(record)
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(record))
    return path


@needs_setup
def test_frozen_fp16_tier_has_complete_lowered_coverage():
    wrapper = lowered_family_from_setup(KITTI_SETUP, "fp16")
    ops = lowered_ops(wrapper.model)
    assert len(ops) == 19 and len({op.name for op in ops}) == 19
    assert all(op.precision == "fp16" and op.frozen for op in ops)
    assert not wrapper.validation_hooks and wrapper.report["backend"] == "lowered-GEMM/fp16"


@needs_setup
@pytest.mark.parametrize("change", [
    lambda r: r.update(status="blocked"),
    lambda r: r.update(precisions=["fp16", "bf16"]),
    lambda r: r.update(weighted_fallbacks=["backbone_2d.blocks.0.1"]),
    lambda r: r.update(calibration_ids=r["calibration_ids"][:99]),
    lambda r: r["implementation_sha256"].update({next(iter(r["implementation_sha256"])): "0" * 64}),
    lambda r: r["linked_evidence_sha256"].update({next(iter(r["linked_evidence_sha256"])): "0" * 64}),
])
def test_factory_rejects_changed_setup(tmp_path, change):
    with pytest.raises(ValueError):
        lowered_family_from_setup(tampered(tmp_path, change), "fp16")


@needs_setup
def test_factory_rejects_tier_outside_family():
    with pytest.raises(ValueError):
        lowered_family_from_setup(KITTI_SETUP, "int8")


@needs_setup
def test_fp4_ranges_must_match_lowered_operators():
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    amax = json.loads(KITTI_SETUP.read_text())["activation_amax"]["fp4"]
    partial = dict(list(amax.items())[:18])

    class Extension:  # never executes: the range check fails during construction
        def pack(self, w, rows, n, activation, scale, reference):
            return None, None, None
    with pytest.raises(ValueError):
        lowered_wrapper(spec, "fp4", Path("data/kitti"), Extension(), None, partial)


def test_output_modeled_reference_rounds_to_gemm_dtype():
    from scripts.prepare_lowered_pointpillars import output_modeled
    op = MatrixOp(torch.randn(16, 32, device="cuda"), torch.randn(16, device="cuda"), "fp16", "t")
    reference = torch.randn(8, 16, device="cuda") * 100 + op.bias
    modeled = output_modeled(op, reference)
    assert torch.equal(modeled, (reference - op.bias).half().float() + op.bias)
