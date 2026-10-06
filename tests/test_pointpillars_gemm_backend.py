"""Check architecture-specific branching and fail-closed arithmetic provenance."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from src.pipeline.pointpillars_gemm_backend import validate_topology, pointpillars_gemm_from_setup
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from scripts.summarize_pointpillars_gemm_instructions import int8_weighted_sites, validate_coverage


def topology(dataset):
    blocks=torch.nn.ModuleList([torch.nn.Sequential(*[
        torch.nn.Conv2d(8,8,3,padding=1) for _ in range(n)]) for n in (4,6,6)])
    kernels=(1,2,4) if dataset=="kitti" else (2,1,2)
    deblocks=torch.nn.ModuleList([torch.nn.Sequential(
        (torch.nn.Conv2d if dataset=="nuscenes" and i==0 else torch.nn.ConvTranspose2d)(
            8,8,k,stride=k),torch.nn.BatchNorm2d(8),torch.nn.ReLU()) for i,k in enumerate(kernels)])
    return SimpleNamespace(blocks=blocks,deblocks=deblocks)


@pytest.mark.parametrize("dataset",["kitti","nuscenes"])
def test_pinned_topology_accepts_correct_downsampling_branch(dataset):
    validate_topology(topology(dataset),dataset)


@pytest.mark.parametrize("mutation",["wrong_count","wrong_branch","overlap","grouped","normalization"])
def test_topology_rejects_unreviewed_architecture(mutation):
    original=topology("nuscenes")
    if mutation=="wrong_count": original.blocks[0]=torch.nn.Sequential(torch.nn.Conv2d(8,8,3))
    elif mutation=="wrong_branch": original.deblocks[0][0]=torch.nn.ConvTranspose2d(8,8,2,stride=2)
    elif mutation=="overlap": original.deblocks[1][0]=torch.nn.ConvTranspose2d(8,8,3,stride=2)
    elif mutation=="grouped": original.deblocks[1][0]=torch.nn.ConvTranspose2d(8,8,1,stride=1,groups=2)
    else: original.deblocks[1][1]=torch.nn.Identity()
    with pytest.raises(ValueError): validate_topology(original,"nuscenes")


@pytest.mark.parametrize("opcode",["HMMA.16816.F16","IMMA.16832.U8.U8","IMMA.16832.S8.U8","QMMA.16832.F32.E4M3","IMMA.16832.S8.S8.UNKNOWN","IDP.4A.U8.U8","IDP.4A.S8.U8"])
def test_signed_operand_proof_rejects_wrong_arithmetic(opcode):
    with pytest.raises(ValueError): int8_weighted_sites([(opcode,1)])


@pytest.mark.parametrize("count",[0,-1,1.5])
def test_signed_operand_proof_requires_real_executed_counters(count):
    with pytest.raises(ValueError): int8_weighted_sites([("IMMA.16832.S8.S8.SAT",count)])


def coverage_fixture(dataset):
    blocks=[{"block":i,"engines":{"int8":{"coverage":{"int8_layers":[f"conv{j}" for j in range(n)]}}}} for i,n in enumerate((4,6,6))]
    setup={"dataset":dataset,"blocks":blocks}
    kernels=[]
    if dataset=="nuscenes": setup["downsample"]={"engines":{"int8":{"coverage":{"int8_layers":["down"]}}}}
    branches=[("blocks."+str(i),[f"conv{j}" for j in range(n)]) for i,n in enumerate((4,6,6))]
    if dataset=="nuscenes": branches.append(("deblocks.0",["down"]))
    for branch,names in branches:
        kernels.extend({"component":"dense_conv","logical_range":branch,"engine_layer":name,
            "logical_operator":"backbone_2d."+branch+"/"+name} for name in names)
    for i in ((1,2) if dataset=="nuscenes" else (0,1,2)):
        name="deblocks."+str(i)+".0"
        kernels.append({"component":"deconv_gemm","logical_range":name,"engine_layer":None,
            "logical_operator":"backbone_2d."+name})
    return setup,kernels


@pytest.mark.parametrize("dataset",["kitti","nuscenes"])
def test_complete_coverage_distinguishes_dataset_branch_geometry(dataset):
    setup,kernels=coverage_fixture(dataset);validate_coverage(kernels,setup,"int8")
    duplicated=copy.deepcopy(kernels);duplicated[-1]=copy.deepcopy(duplicated[-2])
    with pytest.raises(ValueError): validate_coverage(duplicated,setup,"int8")
    with pytest.raises(ValueError): validate_coverage(kernels[:-1],setup,"int8")


@pytest.mark.parametrize("dataset,precision",[(d,p) for d in ("kitti","nuscenes") for p in ("fp16","int8")])
def test_actual_candidate_preserves_fp32_norm_and_openpcdet_forward(dataset,precision,tmp_path):
    setup=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-int8/setup.json")
    if not setup.exists() or json.loads(setup.read_text())["status"]!="passed":
        pytest.skip("Local frozen candidate required")
    wrapper=pointpillars_gemm_from_setup(setup,precision)
    original_state=torch.load(wrapper.checkpoint,map_location="cpu",weights_only=False)["model_state"]
    backbone=wrapper.model.backbone_2d
    assert sum(m is backbone for m in wrapper.model.module_list)==1
    assert (backbone.downsample is not None)==(dataset=="nuscenes")
    assert sum(isinstance(m,NonOverlapDeconv) for m in backbone.modules())==(2 if dataset=="nuscenes" else 3)
    checks=[]
    for index,branch in backbone.deblocks.items():
        for key,value in branch[1].state_dict().items():
            assert torch.equal(value.cpu(),original_state["backbone_2d.deblocks."+index+".1."+key])
        def check(module,inputs):
            assert module.weight.dtype==torch.float32 and inputs[0].dtype==torch.float32
            checks.append(True)
        branch[1].register_forward_pre_hook(check)
    record=json.loads(setup.read_text());frame=record["calibration_ids"][0]
    raw=wrapper.load_frame(frame) if dataset=="kitti" else wrapper.load_calibration_frame(frame)
    with torch.inference_mode():
        staged=wrapper.run(raw)
        batch=wrapper.pillarize(raw)
        assert not any(k.startswith("gt_") for k in batch)
        native,_=wrapper.model(batch)
    assert len(checks)==(4 if dataset=="nuscenes" else 6)
    for a,b in zip(staged,native):
        for key in ("pred_labels","pred_boxes","pred_scores"):
            torch.testing.assert_close(a[key],b[key],rtol=0 if key=="pred_labels" else 1e-5,atol=0 if key=="pred_labels" else 1e-6)
    # Reject a stale implementation without attempting deployment construction.
    record["implementation_sha256"]["src/pipeline/pointpillars_gemm_backend.py"]="0"*64
    invalid=tmp_path/"setup.json";invalid.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="evidence changed"): pointpillars_gemm_from_setup(invalid,precision)


def test_native_signed_simt_int8_dot_product_is_disclosed():
    sites=int8_weighted_sites([("IDP.4A.S8.S8 R0, R1, R2, R0",23)])
    assert sites[0]["matrix_accumulator_precision"]=="INT32"
    assert sites[0]["opcode"]=="IDP.4A.S8.S8"

@pytest.mark.parametrize("precision",["bf16","fp8","fp4","int4"])
def test_candidate_does_not_claim_unimplemented_tiers(precision):
    setup=Path("experiments/phase_a_setup/2026-10-05-pp-kitti-gemm-int8/setup.json")
    if not setup.exists():
        pytest.skip("Local frozen candidate required")
    with pytest.raises(ValueError,match="Passed matched"):
        pointpillars_gemm_from_setup(setup,precision)
