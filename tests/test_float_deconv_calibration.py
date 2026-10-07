"""Regression checks for range selection and independent native deconvolution geometry."""
import math
import pytest
import torch
import torch.nn.functional as F
from src.pipeline.mse_calibration import histogram_mse_range
from src.pipeline.native_float_deconv import NativeFloatDeconv


def test_histogram_mse_can_recover_tail_without_heldout_data():
    centers=torch.linspace(0.01,16.,256,dtype=torch.float64)
    counts=torch.ones_like(centers)
    result=histogram_mse_range(counts,centers,0.02)
    assert result["histogram_mse"]<result["entropy_histogram_mse"]
    assert result["positive_endpoint"]>127*0.02


def test_entropy_range_wins_an_exact_objective_tie():
    centers=torch.linspace(0.01,16.,256,dtype=torch.float64)
    counts=torch.zeros_like(centers);counts[200]=1
    result=histogram_mse_range(counts,centers,float(centers[200])/127)
    assert result["selected_index"]==0
    assert result["histogram_mse"]==0


@pytest.mark.parametrize("mutation",["empty","nan","negative","unordered","bad_scale"])
def test_mse_rejects_invalid_training_statistics(mutation):
    centers=torch.linspace(0.01,16.,256,dtype=torch.float64)
    counts=torch.ones_like(centers);scale=0.02
    if mutation=="empty": counts.zero_()
    if mutation=="nan": counts[10]=float("nan")
    if mutation=="negative": counts[10]=-1
    if mutation=="unordered": centers[10]=centers[11]
    if mutation=="bad_scale": scale=0
    with pytest.raises(ValueError): histogram_mse_range(counts,centers,scale)


@pytest.mark.parametrize("precision",["bf16","fp8"])
@pytest.mark.parametrize("kernel",[1,2,4])
def test_native_deconv_matches_independent_geometry_with_unaligned_channels(precision,kernel):
    if not torch.cuda.is_available(): pytest.skip("CUDA required")
    torch.manual_seed(7331)
    original=torch.nn.ConvTranspose2d(3,5,kernel,stride=kernel,bias=True).cuda().eval()
    value=torch.randn(2,3,5,7,device="cuda")
    # Deliberately exceed the frozen FP8 endpoint; a dynamic per-call scale is incorrect here.
    value[0,0,0,0]=20.
    adapter=NativeFloatDeconv(original,precision,input_scale=0.01)
    with torch.inference_mode():
        actual=adapter(value)
        if precision=="bf16":
            x=value.bfloat16().float();w=original.weight.bfloat16().float()
        else:
            x=(value/0.01).clamp(-448,448).to(torch.float8_e4m3fn).float()*0.01
            scale=original.weight.abs().max().clamp_min(1e-8)/448
            w=(original.weight/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale
        expected=F.conv_transpose2d(x,w,original.bias,stride=kernel)
    assert actual.shape==(2,5,5*kernel,7*kernel)
    assert actual.isfinite().all()
    assert float((actual-expected).norm()/expected.norm())<0.005


@pytest.mark.parametrize("kwargs",[{"kernel_size":3,"stride":2},{"kernel_size":2,"stride":2,"padding":1},
    {"kernel_size":2,"stride":2,"groups":2},{"kernel_size":2,"stride":2,"dilation":2}])
def test_float_lowering_rejects_unsupported_detector_geometry(kwargs):
    original=torch.nn.ConvTranspose2d(4,4,**kwargs)
    with pytest.raises(ValueError): NativeFloatDeconv(original,"bf16")


@pytest.mark.parametrize("scale",[None,0.,-1.,math.inf,math.nan])
def test_fp8_never_silently_uses_a_missing_or_invalid_training_scale(scale):
    original=torch.nn.ConvTranspose2d(3,5,2,stride=2)
    with pytest.raises(ValueError): NativeFloatDeconv(original,"fp8",input_scale=scale)
