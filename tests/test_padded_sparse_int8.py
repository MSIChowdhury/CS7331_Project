"""Verify padding semantics, sparse coordinates, and deployment audit separation."""
import pytest
import torch
import spconv.pytorch as spconv
from src.pipeline.padded_sparse_int8 import PaddedSparseInt8, SparseInt8ReferenceAudit
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.sparse_int8 import aligned_features


@pytest.fixture(autouse=True)
def exact_fp32_reference():
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


@pytest.mark.parametrize("incoming,outgoing,subm", [(4,16,True), (16,16,True), (16,32,False)])
def test_sparse_padded_channels_match_quantized_reference(incoming, outgoing, subm):
    torch.manual_seed(7331)
    factory = spconv.SubMConv3d if subm else spconv.SparseConv3d
    original = factory(incoming, outgoing, 3, padding=1, bias=True).cuda().eval()
    features = torch.randn(32, incoming, device="cuda")
    indices = torch.tensor([[0,z,y,x] for z in range(2) for y in range(4) for x in range(4)],
                           device="cuda", dtype=torch.int32)
    source = spconv.SparseConvTensor(features, indices, [4,6,6], 1)
    adapter = PaddedSparseInt8(original, .03, .03, "test")
    auditor = SparseInt8ReferenceAudit(adapter, original)
    with torch.inference_mode():
        checked = auditor(source)
        deployed = adapter(spconv.SparseConvTensor(features, indices, [4,6,6], 1))
    values = aligned_features(deployed.indices, deployed.features, checked.indices,
                              checked.spatial_shape, checked.batch_size)
    torch.testing.assert_close(checked.features, values, rtol=0, atol=0)
    assert checked.features.shape[1] == outgoing
    assert not any(isinstance(m, SparseInt8ReferenceAudit) for m in adapter.modules())
    assert not adapter._forward_hooks
    assert not hasattr(adapter, "checks")
    padded_weight = adapter.native.weight().dequantize()
    assert torch.count_nonzero(padded_weight[..., incoming:]) == 0
    assert torch.count_nonzero(padded_weight[outgoing:]) == 0
    assert auditor.checks[-1]["max_quantization_steps_vs_reference"] <= 2.01


@pytest.mark.parametrize("scale", [0., -1., float("nan"), float("inf")])
def test_sparse_rejects_invalid_frozen_scales(scale):
    original = spconv.SubMConv3d(4,16,3).cuda()
    with pytest.raises(ValueError, match="Finite positive"):
        PaddedSparseInt8(original, scale, .1, "invalid")


@pytest.mark.parametrize("kernel,shape", [(1,(1,17,1,1)), (2,(2,17,3,5)), (4,(1,17,2,2))])
def test_deconv_gemm_matches_integer_reference_and_preserves_reshape(kernel, shape):
    torch.manual_seed(7331)
    original = torch.nn.ConvTranspose2d(17,19,kernel,stride=kernel,bias=True).cuda().eval()
    value = torch.randn(shape,device="cuda")
    adapter = NonOverlapDeconv(original,"int8",.025)
    with torch.inference_mode():
        output = adapter(value)
        reference = adapter.quantized_reference(value)
    torch.testing.assert_close(output,reference,rtol=1e-5,atol=1e-5)
    # Independently use exact CPU INT64 matrix arithmetic, including row tails.
    xq=(value.cpu().permute(0,2,3,1).reshape(-1,17)/.025).round().clamp(-127,127).long()
    wq=adapter.weight[:17,:19*kernel*kernel].cpu().long()
    integers=xq @ wq
    expected=integers.float()*(.025*adapter.weight_scales.cpu())
    n,_,h,w=shape
    expected=expected.reshape(n,h,w,19,kernel,kernel).permute(0,3,1,4,2,5).reshape(n,19,h*kernel,w*kernel)
    expected=expected+adapter.bias.cpu()[None,:,None,None]
    torch.testing.assert_close(output.cpu(),expected,rtol=0,atol=0)


def test_deconv_fp16_matches_original_and_rejects_overlap():
    original=torch.nn.ConvTranspose2d(32,32,2,stride=2,bias=True).cuda().eval()
    value=torch.randn(1,32,3,5,device="cuda")
    with torch.inference_mode():
        output=NonOverlapDeconv(original,"fp16")(value)
        expected=original.half()(value.half()).float()
    torch.testing.assert_close(output,expected,rtol=.002,atol=.002)
    bad=torch.nn.ConvTranspose2d(32,32,3,stride=2).cuda()
    with pytest.raises(ValueError,match="non-overlapping"):
        NonOverlapDeconv(bad,"int8",.1)


def test_matched_fp16_pipeline_keeps_original_fp32_normalization():
    from pathlib import Path
    from src.pipeline.second_matched_backend import SecondMatchedGemmBackend, SparseFp16Boundary
    setup = Path("experiments/phase_a_setup/2026-10-05-second-gemm-native-int8/setup.json")
    if not setup.exists():
        pytest.skip("Frozen SECOND setup engines required")
    wrapper = SecondMatchedGemmBackend(Path("data/kitti").resolve(), "fp16", setup)
    checkpoint = torch.load(wrapper.checkpoint, map_location="cpu", weights_only=False)["model_state"]
    observed = []
    handles = []
    for name, module in wrapper.model.backbone_3d.named_modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            for key, value in module.state_dict().items():
                assert torch.equal(value.cpu(), checkpoint["backbone_3d."+name+"."+key])
            def check(module, inputs):
                assert inputs[0].dtype == torch.float32
                assert module.weight.dtype == torch.float32
                observed.append(True)
            handles.append(module.register_forward_pre_hook(check))
    adapters = [m for m in wrapper.model.backbone_3d.modules() if isinstance(m, SparseFp16Boundary)]
    assert len(adapters) == 12
    assert all(m.native.weight.dtype == torch.float16 for m in adapters)
    with torch.inference_mode():
        predictions = wrapper.run(wrapper.load_frame("000095"))
    for handle in handles:
        handle.remove()
    assert len(observed) == 12
    assert torch.isfinite(predictions[0]["pred_scores"]).all()
    assert not wrapper.model.backbone_3d._forward_pre_hooks
