"""Build the frozen lowered PointPillars FP16/FP4 family (W3) on one dataset."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from src.data.kitti_manifest import sha256, verify_files, frame_paths
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, check_artifact
from src.pipeline.lowered_family import FAMILY_TIERS, WEIGHTED_OPERATORS, lowered_family_from_setup, lowered_wrapper
from src.pipeline.matrix_lowering import load_packed_fp4, lowered_ops, set_calibrating, source_identity
from src.pipeline.stage_harness import StageHarness, validate_predictions

BACKEND = "lowered-GEMM/matched-FP16-FP4"
REFERENCE_REL_L2 = 3e-3
# GEMM output dtype per tier: torch.mm FP16 writes FP16; the CUTLASS 79a NVFP4 GEMM
# accumulates in FP32 and writes BF16. The reference models that rounding, then adds bias.
GEMM_OUTPUT_DTYPE = {"fp16": torch.float16, "fp4": torch.bfloat16}


def output_modeled(op, reference):
    bias = 0 if op.bias is None else op.bias
    return (reference - bias).to(GEMM_OUTPUT_DTYPE[op.precision]).float() + bias


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"lowered_matched_family","configuration":spec["id"],"pipeline":"pointpillars","dataset":args.dataset,
        "precisions":list(FAMILY_TIERS[spec["id"]]),"weighted_operators_per_tier":WEIGHTED_OPERATORS[spec["id"]],
        "weighted_fallbacks":[],"study_results":False,"phase_b_ready":False,
        "accuracy":"not evaluated","latency":"not benchmarked",
        "normalization":"VFE/head FP32; inference BatchNorm folded into lowered block convolutions; deblock BatchNorm FP32",
        "recipe":{"fp16":"FP16 operands, cuBLAS FP32 matrix accumulation",
            "fp4":"NVFP4 E2M1 operands, 16-element E4M3 block scales, frozen FP32 global scales (weight absmax; "
                  "activation absmax over the 100 frozen training tensors with the FP32 upstream path), FP32 accumulation"},
        "geometry":"K padded to 32, N to 16, M to 32; identical across tiers",
        "activation_amax":{},"reference_checks":{},"pipeline_checks":{}}
    def save(): (args.output/"setup.json").write_text(json.dumps(record,indent=2)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json" if args.dataset=="kitti"
            else "experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json")
        manifest=json.loads(manifest_path.read_text()); ids=manifest["roles"]["calibration"]
        if len(ids)!=100 or len(set(ids))!=100 or not set(ids)<=set(manifest["roles"]["controller_train"]) or set(ids)&set(manifest["roles"]["full_validation"]):
            raise ValueError("Exactly 100 frozen training-only calibration identities required")
        # Reuse the original frozen FP32 producer tensors (spatial features) and their recorded digests.
        prior_path=Path("experiments/phase_a_setup/2026-10-04-pp-"+args.dataset+"-native-calibrated/setup.json")
        diagnosis_path=Path("experiments/phase_a_setup/2026-10-05-int8-frozen-"+args.dataset+"-minmax/diagnosis.json")
        prior=json.loads(prior_path.read_text()); diagnosis=json.loads(diagnosis_path.read_text())
        if any(r["status"]!="passed" or r["manifest_sha256"]!=sha256(manifest_path) for r in (prior,diagnosis)) or prior["frames"]!=ids:
            raise ValueError("Successful original frozen producer evidence required")
        paths=[prior_path.parent/"cache"/("calibration_"+frame+".npy") for frame in ids]
        frozen=diagnosis["calibration_inputs"]
        if [r["frame"] for r in frozen]!=ids or [sha256(path) for path in paths]!=[r["sha256"] for r in frozen]:
            raise ValueError("Original training producer tensors changed")
        artifacts=((Path("weights")/spec["checkpoint"],spec["checkpoint_sha256"]),
            (Path("/opt/OpenPCDet/tools/cfgs")/spec["config"],spec["config_sha256"]),
            (Path("/opt/OpenPCDet/tools/cfgs/dataset_configs")/spec["dataset_config"],DATASET_CONFIG_HASHES[spec["dataset_config"]]))
        if any(check_artifact(path,expected)["status"]!="passed" for path,expected in artifacts):
            raise ValueError("Pinned model/configuration changed")
        if args.dataset=="kitti":
            required={p for frame in ids for p in frame_paths(frame)}
            files=[r for r in manifest["files"] if r["path"] in required]
            if len(files)!=400: raise ValueError("Incomplete calibration file manifest")
        else: files=manifest["files"]+manifest["tables"]
        integrity=verify_files(Path(manifest["root"]),files)
        if integrity["status"]!="passed": raise ValueError("Calibration raw-input integrity failed")
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        extension_cache=args.output/"cache"/"nvfp4";extension=load_packed_fp4(extension_cache)
        nuscenes_manifest=manifest_path if args.dataset=="nuscenes" else None
        record.update(manifest_path=str(manifest_path),manifest_sha256=sha256(manifest_path),
            calibration_ids=ids,input_integrity=integrity,checkpoint_sha256=spec["checkpoint_sha256"],
            config_sha256=spec["config_sha256"],dataset_config_sha256=DATASET_CONFIG_HASHES[spec["dataset_config"]],
            openpcdet_commit=OPENPCDET_COMMIT,gpu=torch.cuda.get_device_name(),extension_cache=str(extension_cache),
            linked_evidence_sha256={str(path):sha256(path) for path in (prior_path,diagnosis_path,*paths)},
            implementation_sha256={**source_identity(),**{str(path):sha256(path) for path in (
                Path(__file__),Path("src/pipeline/lowered_family.py"),Path("src/pipeline/pointpillars.py"),
                Path("src/pipeline/nuscenes.py"),Path("src/pipeline/configurations.py"),Path("src/pipeline/stage_harness.py"))}})
        def tensor(path): return torch.from_numpy(np.load(path)).cuda()
        with torch.inference_mode():
            # Producer reproduction: the frozen tensors are exactly the deployed upstream output.
            check=lowered_wrapper(spec,"fp16",Path("data/kitti"),None,nuscenes_manifest)
            record["producer_checks"]=[]
            for frame,path in zip(ids[:3],paths[:3]):
                raw=check.load_frame(frame) if args.dataset=="kitti" else check.load_calibration_frame(frame)
                torch.testing.assert_close(check.pfn(check.pillarize(raw))["spatial_features"].float(),tensor(path),rtol=0,atol=0)
                record["producer_checks"].append({"frame":frame,"exact":True})
            del check
            # Calibration: every operator observes its input on the FP32 upstream path.
            for precision in record["precisions"]:
                bounded()
                observer=lowered_wrapper(spec,precision,Path("data/kitti"),extension,nuscenes_manifest)
                pending=[op for op in lowered_ops(observer.model) if not op.frozen]
                if not pending: continue
                set_calibrating(observer.model,True)
                for path in paths:
                    bounded();observer.model.backbone_2d({"spatial_features":tensor(path)})
                record["activation_amax"][precision]={op.name:op.observed_amax for op in pending}
                del observer
            save()
            for precision in record["precisions"]:
                bounded()
                deployed=lowered_wrapper(spec,precision,Path("data/kitti"),extension if precision=="fp4" else None,
                                         nuscenes_manifest,record["activation_amax"].get(precision))
                ops=lowered_ops(deployed.model);inputs={}
                hooks=[op.register_forward_hook(lambda m,i,o:inputs.__setitem__(m.name,(i[0].clone(),o.clone()))) for op in ops]
                rows=[]
                for frame,path in zip(ids[:3],paths[:3]):
                    inputs.clear();deployed.model.backbone_2d({"spatial_features":tensor(path)})
                    if set(inputs)!={op.name for op in ops}: raise ValueError("Not every lowered operator executed")
                    for op in ops:
                        x,y=inputs[op.name];reference=op.quantized_reference(x);modeled=output_modeled(op,reference)
                        error=float((y-modeled).norm()/modeled.norm().clamp_min(1e-12))
                        raw_error=float((y-reference).norm()/reference.norm().clamp_min(1e-12))
                        if not bool(y.isfinite().all()) or error>REFERENCE_REL_L2:
                            raise ValueError("Native tier differs from restored-operand reference at "+op.name)
                        rows.append({"frame":frame,"operator":op.name,"rel_l2_vs_restored_operands":error,
                            "rel_l2_vs_fp32_output_reference":raw_error,"rows":x.shape[0]})
                for hook in hooks: hook.remove()
                record["reference_checks"][precision]={"status":"passed","threshold_rel_l2":REFERENCE_REL_L2,
                    "gemm_output_dtype":str(GEMM_OUTPUT_DTYPE[precision]),
                    "reference":"FP32 product of restored quantized operands, rounded to the GEMM output dtype, plus FP32 bias",
                    "operators":[op.describe() for op in ops],"max_rel_l2":max(r["rel_l2_vs_restored_operands"] for r in rows),
                    "max_rel_l2_vs_fp32_output_reference":max(r["rel_l2_vs_fp32_output_reference"] for r in rows),"checks":rows}
                save();del deployed
            # Stage checks run on the exact factory used by later capture and evaluation.
            record["status"]="passed";save()
            for precision in record["precisions"]:
                bounded()
                deployed=lowered_family_from_setup(args.output/"setup.json",precision)
                harness=StageHarness(deployed,"pointpillars",BACKEND)
                record["pipeline_checks"][precision]=[]
                for frame in ids[:2]:
                    bounded()
                    raw=deployed.load_frame(frame) if args.dataset=="kitti" else deployed.load_calibration_frame(frame)
                    _,_,n=harness.check_frame(raw)
                    harness.remove_diagnostics()
                    validate_predictions(deployed.run(raw),len(deployed.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
                    record["pipeline_checks"][precision].append({"frame":frame,"status":"passed",
                        "actual_openpcdet_forward_equivalent":True,"all_stage_ablations_equivalent":True,
                        "isolated_nms_equivalent":True,"diagnostic_hooks_removed":not deployed.validation_hooks,
                        "detections":n,"numerical_check":harness.validation})
                del deployed,harness
        record.update(status="passed",elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)},elapsed_seconds=time.monotonic()-started)
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps({k:record.get(k) for k in ("status","elapsed_seconds","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
