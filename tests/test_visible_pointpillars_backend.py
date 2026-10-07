"""Verify the matched baseline and actual production detector boundary."""
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from src.pipeline.visible_pointpillars_backend import VisibleFloatDeconv, visible_pointpillars_from_setup

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_fp16_preserves_original_weights_and_nonoverlap_geometry():
    torch.manual_seed(7331)
    original=torch.nn.ConvTranspose2d(17,5,2,stride=2,bias=True).cuda().eval()
    # This value distinguishes direct FP16 rounding from BF16 then FP16.
    with torch.no_grad(): original.weight[0,0,0,0]=0.1002
    layer=VisibleFloatDeconv(original,"fp16",None,"fixture")
    value=torch.randn(1,17,3,5,device="cuda")
    with torch.inference_mode():
        actual=layer(value)
        restored=F.conv_transpose2d(value.half().float(),original.weight.half().float(),
            original.bias,stride=2)
    torch.testing.assert_close(actual,restored,rtol=1e-3,atol=1e-3)
    assert actual.shape==(1,5,6,10) and actual.dtype==torch.float32
    assert layer.weight[0,0]==original.weight[0,0,0,0].half()
    assert layer.weight[0,0]!=original.weight[0,0,0,0].bfloat16().half()

@pytest.mark.parametrize("dataset,precision",[(d,p) for d in ("kitti","nuscenes") for p in ("fp16","bf16","fp8")])
def test_visible_family_actual_detector_and_frozen_fp32_normalization(dataset,precision):
    path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-visible-family"+
        ("-v2" if dataset=="nuscenes" else ""))/"setup.json"
    if not path.exists() or not torch.cuda.is_available(): pytest.skip("Local frozen CUDA family required")
    record=json.loads(path.read_text());wrapper=visible_pointpillars_from_setup(path,precision)
    backbone=wrapper.model.backbone_2d
    state=torch.load(wrapper.checkpoint,map_location="cpu",weights_only=False)["model_state"]
    assert sum(m is backbone for m in wrapper.model.module_list)==1
    for i,branch in backbone.deblocks.items():
        if isinstance(branch[0],VisibleFloatDeconv):
            assert branch[0].precision==precision
            assert branch[0].padded_in%16==0 and branch[0].padded_columns%16==0
        for key,value in branch[1].state_dict().items():
            assert value.dtype in (torch.float32,torch.int64)
            assert torch.equal(value.cpu(),state["backbone_2d.deblocks."+i+".1."+key])
    frame=record["calibration_ids"][0]
    raw=wrapper.load_frame(frame) if dataset=="kitti" else wrapper.load_calibration_frame(frame)
    with torch.inference_mode():
        staged=wrapper.run(raw);native,_=wrapper.model(wrapper.pillarize(raw))
    assert not wrapper.validation_hooks
    for left,right in zip(native,staged):
        for key in ("pred_labels","pred_boxes","pred_scores"):
            torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,
                atol=0 if key=="pred_labels" else 1e-6)
