"""Native lowered GEMM tiers match restored-operand references; sparse lowering matches spconv."""
import pytest
import torch
from src.pipeline.matrix_lowering import (LOWERED_PRECISIONS, LoweredConv2d, LoweredDeconv2d,
                                          MatrixOp, freeze_all, load_packed_fp4, set_calibrating)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def exact_fp32_references():
    # cuDNN defaults to TF32 for FP32 convolutions, which would perturb references.
    prior = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prior


@pytest.fixture(scope="module")
def extension(tmp_path_factory):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Native FP4 target is SM120")
    return load_packed_fp4(tmp_path_factory.mktemp("nvfp4"))


def calibrated(op, x):
    if not op.frozen:
        op.calibrating = True
        op(x)
        op.calibrating = False
        op.freeze()
    return op


@pytest.mark.parametrize("precision", LOWERED_PRECISIONS)
@pytest.mark.parametrize("shape", [(5, 108, 16), (1000, 576, 64), (37, 2, 192)])
def test_tier_matches_restored_operand_reference(extension, precision, shape):
    torch.manual_seed(0)
    m, k, n = shape
    w, b, x = (torch.randn(n, k, device="cuda") * 0.05, torch.randn(n, device="cuda"),
               torch.randn(m, k, device="cuda"))
    op = calibrated(MatrixOp(w, b, precision, "t", extension), x)
    y, ref = op(x), op.quantized_reference(x)
    assert y.shape == (m, n) and y.dtype == torch.float32
    assert float((y - ref).norm() / ref.norm()) < 3e-3


def test_uncalibrated_low_precision_operator_refuses_to_run(extension):
    op = MatrixOp(torch.randn(16, 32, device="cuda"), None, "fp4", "t", extension)
    with pytest.raises(ValueError):
        op(torch.randn(4, 32, device="cuda"))
    with pytest.raises(ValueError):
        op.freeze()


def test_fp4_weight_scale_layout_is_independent_of_rows(extension):
    w = torch.randn(64, 576, device="cuda")
    first, second = extension.pack(w, 128, 64, False, 0.01, False), extension.pack(w, 1024, 64, False, 0.01, False)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


def test_fp4_requires_extension_and_unknown_tier_rejected():
    w = torch.randn(16, 32, device="cuda")
    with pytest.raises(ValueError):
        MatrixOp(w, None, "fp4", "t")
    with pytest.raises(ValueError):
        MatrixOp(w, None, "int4", "t")


def test_dense_lowering_matches_torch_in_fp32_calibration_path():
    torch.manual_seed(1)
    conv = torch.nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False).cuda()
    bn = torch.nn.BatchNorm2d(16).cuda().eval()
    bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 2)
    deconv = torch.nn.ConvTranspose2d(16, 4, 2, stride=2, bias=False).cuda()
    x = torch.randn(1, 8, 20, 18, device="cuda")
    lowered = torch.nn.Sequential(LoweredConv2d(conv, bn, "fp8", "c"), LoweredDeconv2d(deconv, "fp8", "d"))
    set_calibrating(lowered, True)
    with torch.no_grad():
        expected = deconv(bn(conv(x)))
        assert torch.allclose(lowered(x), expected, rtol=1e-4, atol=1e-4)
        set_calibrating(lowered, False)
        freeze_all(lowered)
        low = lowered(x)
    assert float((low - expected).norm() / expected.norm()) < 0.1


def test_sparse_lowering_matches_spconv_fp32():
    spconv = pytest.importorskip("spconv.pytorch")
    from src.pipeline.sparse_lowering import LoweredSparseConv
    torch.manual_seed(2)
    shape = [20, 30, 30]
    coords = torch.unique(torch.randint(0, 20, (800, 3), device="cuda") * torch.tensor([1, 1, 1], device="cuda"), dim=0)
    indices = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32, device="cuda"), coords.int()], 1)
    features = torch.randn(len(indices), 4, device="cuda")
    net = spconv.SparseSequential(
        spconv.SubMConv3d(4, 16, 3, padding=1, bias=False, indice_key="s1"),
        spconv.SubMConv3d(16, 16, 3, padding=1, bias=False, indice_key="s1"),
        spconv.SparseConv3d(16, 32, 3, stride=2, padding=1, bias=False, indice_key="d2"),
        spconv.SubMConv3d(32, 32, 3, padding=1, bias=False, indice_key="s2")).cuda().eval()
    # A calibrated tier exposes the exact FP32 path through the same lowering.
    lowered = spconv.SparseSequential(*[LoweredSparseConv(m, "fp8", str(i)) for i, m in enumerate(net)])
    set_calibrating(lowered, True)
    with torch.no_grad():
        expected = net(spconv.SparseConvTensor(features, indices, shape, 1)).dense()
        actual = lowered(spconv.SparseConvTensor(features, indices, shape, 1)).dense()
    assert float((actual - expected).norm() / expected.norm()) < 1e-5
