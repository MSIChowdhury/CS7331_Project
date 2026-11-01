"""The operand-first glue is bitwise equal to the W2 glue and is required for lowered cells."""
import json
from pathlib import Path
import pytest
import torch
from src.data.kitti_manifest import sha256
from src.pipeline import fast_lowering
from src.pipeline.matrix_lowering import LoweredConv2d, LoweredDeconv2d, MatrixOp

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
TIERS = ["fp16", "bf16", "fp8", "int8"]


@pytest.fixture(autouse=True)
def restored():
    yield
    fast_lowering.uninstall()


def frozen(module, x, tier):
    ops = [module] if isinstance(module, MatrixOp) else [module.op]
    for op in ops:
        if not op.frozen:
            op.freeze(float(x.abs().max()))
    return module


def both(module, x):
    fast_lowering.uninstall()
    before = module(x)
    fast_lowering.install()
    return before, module(x)


@cuda
@pytest.mark.parametrize("tier", TIERS)
def test_matrix_operand_first_is_bitwise_equal(tier):
    torch.manual_seed(0)
    x = torch.randn(45, 70, device="cuda")
    op = frozen(MatrixOp(torch.randn(19, 70, device="cuda"), torch.randn(19, device="cuda"), tier, "t"), x, tier)
    before, after = both(op, x)
    assert after.dtype == before.dtype == torch.float32 and torch.equal(before, after)


@cuda
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("stride", [1, 2])
def test_convolution_operand_first_is_bitwise_equal(tier, stride):
    torch.manual_seed(1)
    conv = torch.nn.Conv2d(12, 20, 3, stride=stride, padding=1, bias=False).cuda()
    bn = torch.nn.BatchNorm2d(20).cuda().eval()
    x = torch.randn(1, 12, 17, 23, device="cuda").relu()
    module = frozen(LoweredConv2d(conv, bn, tier, "c"), x, tier)
    before, after = both(module, x)
    assert torch.equal(before, after)


@cuda
@pytest.mark.parametrize("tier", TIERS)
def test_deconvolution_operand_first_is_bitwise_equal(tier):
    torch.manual_seed(2)
    deconv = torch.nn.ConvTranspose2d(16, 8, 2, stride=2, bias=False).cuda()
    x = torch.randn(1, 16, 9, 7, device="cuda")
    module = frozen(LoweredDeconv2d(deconv, tier, "d"), x, tier)
    before, after = both(module, x)
    assert torch.equal(before, after)


@cuda
def test_calibration_keeps_the_fp32_observation_path():
    x = torch.randn(40, 32, device="cuda")
    op = MatrixOp(torch.randn(16, 32, device="cuda"), None, "fp8", "t")
    op.calibrating = True
    fast_lowering.install()
    output = op(x)
    assert op.observed_amax == pytest.approx(float(x.abs().max())) and output.dtype == torch.float32


def test_stamp_requires_the_installed_glue(tmp_path):
    record = tmp_path / "accuracy.json"
    record.write_text(json.dumps({"status": "passed"}))
    with pytest.raises(RuntimeError):
        fast_lowering.stamp(record)


def test_lowered_family_without_glue_evidence_is_refused():
    path = Path("experiments/phase_a_setup/2026-10-31-dsvt-lowered-registration/dsvt_kitti-lowered_family/family.json")
    if not path.exists():
        pytest.skip("Frozen W5 registration required")
    with pytest.raises(ValueError):
        fast_lowering.lowered_family_evidence({"status": "passed", "family": {"path": str(path), "sha256": sha256(path)}})


def test_cells_without_a_lowered_family_are_untouched():
    assert fast_lowering.lowered_family_evidence({"status": "passed"}) is None
    w1 = Path("experiments/phase_a_setup/2026-10-29-pointpillars-family-registration/"
              "pointpillars_kitti-pointpillars_gemm/family.json")
    if w1.exists():
        assert fast_lowering.lowered_family_evidence({"family": {"path": str(w1), "sha256": sha256(w1)}}) is None
