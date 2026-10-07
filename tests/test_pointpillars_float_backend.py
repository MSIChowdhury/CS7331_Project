"""Candidate dispatch and precision evidence must stay fail closed."""
import copy,json
from pathlib import Path
import pytest
import torch
from src.pipeline.pointpillars_float_backend import pointpillars_float_from_setup
from src.pipeline.native_float_deconv import NativeFloatDeconv
from scripts.summarize_native_float_deconv import weighted_sites
from scripts.summarize_pointpillars_float_blocks import validate_block_coverage
from scripts.summarize_pointpillars_float_instructions import validate_coverage


@pytest.mark.parametrize("precision,opcode",[("bf16","HMMA.16816.F32.BF16"),
    ("fp8","QMMA.16832.F32.E4M3.E4M3"),("fp4","OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X")])
def test_requested_native_arithmetic_needs_executed_counters(precision,opcode):
    assert weighted_sites([(opcode,3)],precision)[0]["executions"]==3
    for count in (0,-1,0.5):
        with pytest.raises(ValueError): weighted_sites([(opcode,count)],precision)


@pytest.mark.parametrize("precision,opcode",[("bf16","HMMA.16816.F32"),
    ("fp8","QMMA.16832.F32.E5M2.E4M3"),("fp4","QMMA.16832.F32.E4M3.E4M3"),
    ("fp4","OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.2X")])
def test_wrong_operands_never_become_native_tier_evidence(precision,opcode):
    with pytest.raises(ValueError): weighted_sites([(opcode,3)],precision)


def test_block_evidence_requires_exact_kernel_counts_at_each_boundary():
    rows=[{"logical_range":"blocks."+str(i)} for i,n in enumerate((4,6,6)) for _ in range(n)]
    rows += [{"logical_range":"deblocks."+str(i)+".0"} for i in range(3)]
    validate_block_coverage(rows,{"dataset":"kitti"})
    with pytest.raises(ValueError): validate_block_coverage(rows[:-1],{"dataset":"kitti"})
    broken=copy.deepcopy(rows);broken[-1]["logical_range"]="deblocks.1.0"
    with pytest.raises(ValueError): validate_block_coverage(broken,{"dataset":"kitti"})


def test_fused_block_names_cannot_satisfy_individual_operator_contract():
    setup={"dataset":"kitti","blocks":[{"block":i,"engines":{"bf16":{"coverage":{"bf16_layers":[
        "conv"+str(j) for j in range(n)]}}}} for i,n in enumerate((4,6,6))]}
    kernels=[{"component":"dense_conv","logical_range":"blocks."+str(i),"engine_layer":"{ForeignNode[opaque]}",
        "logical_operator":"opaque"} for i,n in enumerate((4,6,6)) for _ in range(n)]
    kernels += [{"component":"deconv_gemm","logical_range":"deblocks."+str(i)+".0","engine_layer":None,
        "logical_operator":"backbone_2d.deblocks."+str(i)+".0"} for i in range(3)]
    with pytest.raises(ValueError,match="Individual weighted TRT layer mapping"): validate_coverage(kernels,setup,"bf16")


@pytest.mark.parametrize("mutation",["status","fallback","calibration","source","precision"])
def test_float_candidate_rejects_changed_provenance(mutation,tmp_path):
    source=Path("experiments/phase_a_setup/2026-10-07-pp-kitti-float-backend/setup.json")
    if not source.exists(): pytest.skip("Local frozen candidate required")
    record=json.loads(source.read_text());precision="bf16"
    if mutation=="status": record["status"]="running"
    elif mutation=="fallback": record["weighted_fallbacks"]=["FP16"]
    elif mutation=="calibration": record["calibration_ids"][0]=record["calibration_ids"][1]
    elif mutation=="source": record["implementation_sha256"]["src/pipeline/pointpillars_float_backend.py"]="0"*64
    else: precision="int8"
    path=tmp_path/"setup.json";path.write_text(json.dumps(record))
    with pytest.raises(ValueError): pointpillars_float_from_setup(path,precision)


@pytest.mark.parametrize("dataset,precision",[(d,p) for d in ("kitti","nuscenes") for p in ("bf16","fp8")])
def test_actual_float_candidate_preserves_original_fp32_norm_and_model_forward(dataset,precision):
    setup_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-float-backend/setup.json")
    if not setup_path.exists() or not torch.cuda.is_available(): pytest.skip("Local CUDA candidate required")
    wrapper=pointpillars_float_from_setup(setup_path,precision)
    record=json.loads(setup_path.read_text());backbone=wrapper.model.backbone_2d
    state=torch.load(wrapper.checkpoint,map_location="cpu",weights_only=False)["model_state"]
    assert sum(m is backbone for m in wrapper.model.module_list)==1
    for i,branch in backbone.deblocks.items():
        assert isinstance(branch[0],NativeFloatDeconv) and branch[0].precision==precision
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
            torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,atol=0 if key=="pred_labels" else 1e-6)
