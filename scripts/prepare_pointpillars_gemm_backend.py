"""Build frozen matched FP16/INT8 PointPillars candidates on both datasets."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from scripts.prepare_native_pointpillars import compile_engine
from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import sha256, verify_files, frame_paths
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, check_artifact
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.second_gemm_backend import BlockExport
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup, validate_topology
from src.pipeline.stage_harness import StageHarness, validate_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "pipeline":"pointpillars","dataset":args.dataset,"precisions":["fp16","int8"],
        "study_results":False,"phase_b_ready":False,"native_backbone_precision_verified":False,
        "accuracy":"not evaluated","latency":"not benchmarked","blocks":[],
        "total_weighted_operator_count":19,"weighted_fallbacks":[],
        "normalization":"VFE/head and GEMM deblock BatchNorm FP32; inference BatchNorm folded into TRT convolutions in both tiers",
        "deconv_recipe":"Signed symmetric W8A8, per-matrix-column weight absmax/127; frozen training input absmax/127; INT32 accumulation; FP32 output/bias/BN",
        "pipeline_checks":{},"deconv_checks":[]}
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
        prior_path=Path("experiments/phase_a_setup/2026-10-04-pp-"+args.dataset+"-native-calibrated/setup.json")
        diagnosis_path=Path("experiments/phase_a_setup/2026-10-05-int8-frozen-"+args.dataset+"-minmax/diagnosis.json")
        prior=json.loads(prior_path.read_text()); diagnosis=json.loads(diagnosis_path.read_text())
        if any(r["status"]!="passed" or r["manifest_sha256"]!=sha256(manifest_path) for r in (prior,diagnosis)) or prior["frames"]!=ids:
            raise ValueError("Successful original frozen producer evidence required")
        paths=[prior_path.parent/"cache"/("calibration_"+frame+".npy") for frame in ids]
        frozen=diagnosis["calibration_inputs"]
        if [r["frame"] for r in frozen]!=ids or [sha256(path) for path in paths]!=[r["sha256"] for r in frozen]:
            raise ValueError("Original training producer tensors changed")
        spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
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
        wrapper=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
            if args.dataset=="kitti" else PointPillarsNuScenes(manifest_path,"fp32"))
        original=wrapper.model.backbone_2d
        validate_topology(original,args.dataset)
        record.update(manifest_path=str(manifest_path),manifest_sha256=sha256(manifest_path),
            calibration_ids=ids,input_integrity=integrity,checkpoint_sha256=spec["checkpoint_sha256"],
            config_sha256=spec["config_sha256"],dataset_config_sha256=DATASET_CONFIG_HASHES[spec["dataset_config"]],
            openpcdet_commit=OPENPCDET_COMMIT,gpu=torch.cuda.get_device_name(),
            input_tensor_sha256={str(path):sha256(path) for path in paths},
            linked_evidence_sha256={str(path):sha256(path) for path in (prior_path,diagnosis_path)},
            implementation_sha256={str(path):sha256(path) for path in (
                Path(__file__),Path("src/pipeline/pointpillars_gemm_backend.py"),Path("src/pipeline/nonoverlap_deconv.py"),
                Path("src/pipeline/second_gemm_backend.py"),Path("src/pipeline/pointpillars.py"),
                Path("src/pipeline/nuscenes.py"),Path("src/pipeline/configurations.py"),
                Path("src/pipeline/tensorrt_backbone.py"),Path("scripts/prepare_native_pointpillars.py"),
                Path("scripts/check_backbone_precision.py"))})
        def build(module,input_paths,directory,count):
            bounded();directory.mkdir()
            cache=directory/"cache";cache.mkdir()
            sample=torch.from_numpy(np.load(input_paths[0])).cuda()
            onnx=cache/"block.onnx"
            torch.onnx.export(BlockExport(module).eval(),sample,str(onnx),
                input_names=["spatial_features"],output_names=["spatial_features_2d"],opset_version=17,dynamo=False)
            fp32,_,_=compile_engine(onnx,"fp32_check",input_paths,cache)
            torch.testing.assert_close(fp32(sample),module(sample),rtol=2e-4,atol=2e-4)
            del fp32
            row={"fp32_export_check":"passed","onnx_sha256":sha256(onnx),"engines":{}}
            engines={}
            for precision in ("fp16","int8"):
                bounded();tier=directory/precision;tier.mkdir();tier_cache=tier/"cache";tier_cache.mkdir()
                print("Building",args.dataset,directory.name,precision,flush=True)
                engine,details,path=compile_engine(onnx,precision,input_paths,tier_cache)
                inspector=tier/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
                coverage=convolution_coverage(details,precision)
                if coverage["native_convolution_layers"]!=count or coverage["fallback_layers"]:
                    raise ValueError("Incomplete requested weighted engine coverage")
                row["engines"][precision]={"engine_path":str(path),"engine_sha256":sha256(path),
                    "inspector_path":str(inspector),"inspector_sha256":sha256(inspector),"coverage":coverage}
                engines[precision]=engine
            return row,engines
        scales=[]; outputs=[]
        with torch.inference_mode():
            # Reproduce producer inputs independently on three real training frames.
            record["producer_checks"]=[]
            for frame,path in zip(ids[:3],paths[:3]):
                raw=wrapper.load_frame(frame) if args.dataset=="kitti" else wrapper.load_calibration_frame(frame)
                actual=wrapper.pfn(wrapper.pillarize(raw))["spatial_features"].float()
                frozen_tensor=torch.from_numpy(np.load(path)).cuda()
                torch.testing.assert_close(actual,frozen_tensor,rtol=0,atol=0)
                record["producer_checks"].append({"frame":frame,"exact":True})
            for i,block in enumerate(original.blocks):
                row,engines=build(block,paths,args.output/("block_"+str(i)),(4,6,6)[i])
                row["block"]=i;row["calibration_input_sha256"]={str(path):sha256(path) for path in paths}
                next_paths=[];maximum=0.
                for frame,path in zip(ids,paths):
                    bounded();value=torch.from_numpy(np.load(path)).cuda()
                    output=engines["int8"](value)
                    if not bool(output.isfinite().all()): raise ValueError("Nonfinite training output")
                    maximum=max(maximum,float(output.abs().max()))
                    outpath=args.output/("block_"+str(i))/"cache"/("output_"+frame+".npy")
                    np.save(outpath,output.cpu().numpy());next_paths.append(outpath)
                row["int8_training_output_sha256"]={str(path):sha256(path) for path in next_paths}
                outputs.append(next_paths);scales.append(max(maximum/127,1e-8))
                record["blocks"].append(row);paths=next_paths;save()
                del engines
            if args.dataset=="nuscenes":
                row,engines=build(original.deblocks[0],outputs[0],args.output/"downsample",1)
                row["calibration_input_sha256"]={str(path):sha256(path) for path in outputs[0]}
                record["downsample"]=row
                del engines
            record["deconv_input_scales"]=scales
            for i,branch in enumerate(original.deblocks):
                if not isinstance(branch[0],torch.nn.ConvTranspose2d): continue
                adapter=NonOverlapDeconv(branch[0],"int8",scales[i],"deblocks."+str(i)+".0")
                for frame,path in zip(ids[:3],outputs[i][:3]):
                    value=torch.from_numpy(np.load(path)).cuda()
                    actual=adapter(value);reference=adapter.quantized_reference(value)
                    torch.testing.assert_close(actual,reference,rtol=1e-5,atol=1e-4)
                    record["deconv_checks"].append({"branch":i,"frame":frame,"status":"passed",
                        "max_abs_vs_quantized_reference":float((actual-reference).abs().max()),
                        "input_and_weight_dtype":"INT8","accumulator_dtype":"INT32",
                        "output_dtype":str(actual.dtype),"shape":list(actual.shape)})
                del adapter
            # Passed numerical/build prerequisites permit constructing the exact factory.
            record["status"]="passed";save()
            for precision in ("fp16","int8"):
                bounded()
                deployed=pointpillars_gemm_from_setup(args.output/"setup.json",precision)
                harness=StageHarness(deployed,"pointpillars","TRT-blocks/GEMM-deblocks")
                record["pipeline_checks"][precision]=[]
                for frame in ids[:2]:
                    bounded()
                    raw=deployed.load_frame(frame) if args.dataset=="kitti" else deployed.load_calibration_frame(frame)
                    cached,_,n=harness.check_frame(raw)
                    native,_=deployed.model(deployed.pillarize(raw))
                    for left,right in zip(native,cached["head_nms"]):
                        for key in ("pred_labels","pred_boxes","pred_scores"):
                            torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,
                                atol=0 if key=="pred_labels" else 1e-6)
                    harness.remove_diagnostics()
                    validate_predictions(native,len(deployed.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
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
