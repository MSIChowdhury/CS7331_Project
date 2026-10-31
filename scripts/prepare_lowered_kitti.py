"""Build a frozen lowered matched family for a KITTI raw-frame configuration (W4 SECOND, W5 DSVT).

Calibration runs the 100 frozen training identities from verified raw inputs
through the original FP32 upstream path; every lowered operator observes its
input while all lowered operators stay on their FP32 product.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import torch
from src.data.kitti_manifest import sha256, verify_files, frame_paths
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, check_artifact
from src.pipeline.lowered_family import FAMILY_TIERS, WEIGHTED_OPERATORS, lowered_family_from_setup, lowered_wrapper
from src.pipeline.matrix_lowering import load_packed_fp4, lowered_ops, set_calibrating, source_identity
from src.pipeline.stage_harness import StageHarness, validate_predictions

MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
REFERENCE_REL_L2 = 3e-3
# GEMM output dtype per tier (torch.mm FP16/BF16; torch._scaled_mm out_dtype BF16; CUTLASS 79a
# NVFP4 writes BF16). The reference models that rounding, then adds the FP32 bias.
GEMM_OUTPUT_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp8": torch.bfloat16, "fp4": torch.bfloat16}
BACKENDS = {"second_kitti": "lowered-GEMM/matched-FP16-BF16-FP8-FP4", "dsvt_kitti": "lowered-GEMM/matched-FP16-FP8-INT8-FP4"}
NORMALIZATION = {
    "second_kitti": "VFE/head FP32; sparse 3D BatchNorm FP32; inference BatchNorm folded into lowered 2D block "
                    "convolutions; deblock BatchNorm FP32",
    "dsvt_kitti": "VFE/head FP32; LayerNorm FP32; position-embedding and deblock BatchNorm FP32; inference "
                  "BatchNorm folded into lowered 2D block convolutions; attention core FP16 SDPA in every tier",
}


def output_modeled(op, reference):
    if op.precision not in GEMM_OUTPUT_DTYPE:
        return reference
    bias = 0 if op.bias is None else op.bias
    return (reference - bias).to(GEMM_OUTPUT_DTYPE[op.precision]).float() + bias


def backbone(wrapper, pipeline, raw):
    """Preprocess, encode and run the full lowered backbone (3D and 2D) of one frame."""
    return StageHarness(wrapper, pipeline, "lowered").backbone(wrapper.pfn(wrapper.pillarize(raw)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configuration",choices=tuple(BACKENDS),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    spec=next(s for s in CONFIGURATIONS if s["id"]==args.configuration)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"lowered_matched_family","configuration":spec["id"],"pipeline":spec["pipeline"],"dataset":"kitti",
        "precisions":list(FAMILY_TIERS[spec["id"]]),"weighted_operators_per_tier":WEIGHTED_OPERATORS[spec["id"]],
        "weighted_fallbacks":[],"study_results":False,"phase_b_ready":False,
        "accuracy":"not evaluated","latency":"not benchmarked","normalization":NORMALIZATION[spec["id"]],
        "recipe":{"fp16":"FP16 operands, cuBLAS FP32 matrix accumulation",
            "bf16":"BF16 operands, cuBLAS FP32 matrix accumulation",
            "fp8":"E4M3 operands; frozen per-tensor scales (weight absmax/448; training activation absmax/448); FP32 accumulation",
            "int8":"Signed symmetric W8A8; per-output-channel weight absmax/127; per-tensor training activation absmax/127; INT32 accumulation",
            "fp4":"NVFP4 E2M1 operands, 16-element E4M3 block scales, frozen FP32 global scales (weight absmax; "
                  "training activation absmax), FP32 accumulation"},
        "calibration_path":"Original FP32 upstream; every lowered operator observes its input on the FP32 product path",
        "geometry":"K padded to 32, N to 16, M to 32; identical across tiers",
        "activation_amax":{},"reference_checks":{},"pipeline_checks":{}}
    def save(): (args.output/"setup.json").write_text(json.dumps(record,indent=2)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        manifest=json.loads(MANIFEST.read_text());roles=manifest["roles"];ids=roles["calibration"]
        heldout=set().union(*(set(roles.get(r,[])) for r in ("full_validation","controller_validation","controller_test")))
        if len(ids)!=100 or len(set(ids))!=100 or not set(ids)<=set(roles["controller_train"]) or set(ids)&heldout:
            raise ValueError("Exactly 100 frozen training-only calibration identities required")
        config_root=Path(spec.get("config_root","/opt/OpenPCDet/tools/cfgs"))
        artifacts=((Path("weights")/spec["checkpoint"],spec["checkpoint_sha256"]),
            (config_root/spec["config"],spec["config_sha256"]),
            (Path("/opt/OpenPCDet/tools/cfgs/dataset_configs")/spec["dataset_config"],DATASET_CONFIG_HASHES[spec["dataset_config"]]))
        if any(check_artifact(path,expected)["status"]!="passed" for path,expected in artifacts):
            raise ValueError("Pinned model/configuration changed")
        required={p for frame in ids for p in frame_paths(frame)}
        files=[r for r in manifest["files"] if r["path"] in required]
        if len(files)!=400: raise ValueError("Incomplete calibration file manifest")
        integrity=verify_files(Path(manifest["root"]),files)
        if integrity["status"]!="passed": raise ValueError("Calibration raw-input integrity failed")
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        extension_cache=args.output/"cache"/"nvfp4";extension=load_packed_fp4(extension_cache)
        root=Path("data/kitti")
        record.update(manifest_path=str(MANIFEST),manifest_sha256=sha256(MANIFEST),
            calibration_ids=ids,input_integrity=integrity,checkpoint_sha256=spec["checkpoint_sha256"],
            config_sha256=spec["config_sha256"],dataset_config_sha256=DATASET_CONFIG_HASHES[spec["dataset_config"]],
            openpcdet_commit=OPENPCDET_COMMIT,gpu=torch.cuda.get_device_name(),extension_cache=str(extension_cache),
            linked_evidence_sha256={str(MANIFEST):sha256(MANIFEST)},
            implementation_sha256={**source_identity(),**{str(path):sha256(path) for path in (
                Path(__file__),Path("src/pipeline/lowered_family.py"),Path("src/pipeline/sparse_lowering.py"),
                Path("src/pipeline/pointpillars.py"),Path("src/pipeline/second.py"),Path("src/pipeline/dsvt.py"),
                Path("src/pipeline/configurations.py"),Path("src/pipeline/stage_harness.py"))}})
        save()
        with torch.inference_mode():
            for precision in record["precisions"]:
                bounded()
                observer=lowered_wrapper(spec,precision,root,extension)
                pending=[op for op in lowered_ops(observer.model) if not op.frozen]
                if not pending: continue
                set_calibrating(observer.model,True)
                for frame in ids:
                    bounded();backbone(observer,spec["pipeline"],observer.load_frame(frame))
                record["activation_amax"][precision]={op.name:op.observed_amax for op in pending}
                del observer;torch.cuda.empty_cache()
            save()
            for precision in record["precisions"]:
                bounded()
                deployed=lowered_wrapper(spec,precision,root,extension if precision=="fp4" else None,
                                         None,record["activation_amax"].get(precision))
                ops=lowered_ops(deployed.model);inputs={}
                hooks=[op.register_forward_hook(lambda m,i,o:inputs.__setitem__(m.name,(i[0].clone(),o.clone()))) for op in ops]
                rows=[]
                for frame in ids[:3]:
                    inputs.clear();backbone(deployed,spec["pipeline"],deployed.load_frame(frame))
                    if set(inputs)!={op.name for op in ops}: raise ValueError("Not every lowered operator executed")
                    for op in ops:
                        x,y=inputs[op.name];reference=op.quantized_reference(x);modeled=output_modeled(op,reference)
                        error=float((y-modeled).norm()/modeled.norm().clamp_min(1e-12))
                        raw_error=float((y-reference).norm()/reference.norm().clamp_min(1e-12))
                        if not bool(y.isfinite().all()) or error>REFERENCE_REL_L2:
                            raise ValueError("Native tier differs from restored-operand reference at "+op.name+": "+str(error))
                        rows.append({"frame":frame,"operator":op.name,"rel_l2_vs_restored_operands":error,
                            "rel_l2_vs_fp32_output_reference":raw_error,"rows":x.shape[0]})
                for hook in hooks: hook.remove()
                record["reference_checks"][precision]={"status":"passed","threshold_rel_l2":REFERENCE_REL_L2,
                    "gemm_output_dtype":str(GEMM_OUTPUT_DTYPE.get(precision,"int32 then FP32 scale")),
                    "reference":"FP32 product of restored quantized operands, rounded to the GEMM output dtype, plus FP32 bias",
                    "operators":[op.describe() for op in ops],"max_rel_l2":max(r["rel_l2_vs_restored_operands"] for r in rows),
                    "max_rel_l2_vs_fp32_output_reference":max(r["rel_l2_vs_fp32_output_reference"] for r in rows),"checks":rows}
                save();del deployed;torch.cuda.empty_cache()
            # Stage checks run on the exact factory used by later capture and evaluation.
            record["status"]="passed";save()
            for precision in record["precisions"]:
                bounded()
                deployed=lowered_family_from_setup(args.output/"setup.json",precision)
                harness=StageHarness(deployed,spec["pipeline"],BACKENDS[spec["id"]])
                record["pipeline_checks"][precision]=[]
                for frame in ids[:2]:
                    bounded()
                    raw=harness.load_frame(frame)
                    _,_,n=harness.check_frame(raw)
                    harness.remove_diagnostics()
                    validate_predictions(deployed.run(raw),len(deployed.config.CLASS_NAMES),7)
                    record["pipeline_checks"][precision].append({"frame":frame,"status":"passed",
                        "actual_openpcdet_forward_equivalent":True,"all_stage_ablations_equivalent":True,
                        "isolated_nms_equivalent":True,"diagnostic_hooks_removed":not deployed.validation_hooks,
                        "detections":n,"numerical_check":harness.validation})
                del deployed,harness;torch.cuda.empty_cache()
        record.update(status="passed",elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)},elapsed_seconds=time.monotonic()-started)
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps({k:record.get(k) for k in ("status","elapsed_seconds","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
