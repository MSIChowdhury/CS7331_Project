"""Build complete BF16/FP8 PointPillars candidates on frozen training evidence."""
import argparse,copy,json,shutil,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup,validate_topology
from src.pipeline.pointpillars_float_backend import pointpillars_float_from_setup
from src.pipeline.stage_harness import StageHarness,validate_predictions
from src.pipeline.study_backends import verify_record
from scripts.prepare_native_pointpillars import compile_engine
from scripts.check_backbone_precision import export_fp8_qdq,convolution_coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"pointpillars_native_float_candidate","pipeline":"pointpillars","dataset":args.dataset,
        "precisions":["bf16","fp8"],"total_weighted_operator_count":19,"weighted_fallbacks":[],
        "study_results":False,"phase_b_ready":False,"native_backbone_precision_verified":False,
        "accuracy":"not evaluated","latency":"not benchmarked","blocks":[],"deconv_input_scales":{},
        "pipeline_checks":{},"producer_checks":[],
        "normalization":"VFE/head and GEMM deblock BatchNorm FP32; convolution inference BN folded into TRT weighted kernels",
        "recipe":"BF16 weighted operands; FP8 E4M3 W8A8 per-tensor frozen training absmax/448, original checkpoint, FP32 GEMM accumulator/BF16 result",
        "held_out_feedback_used":False}
    def save(): (args.output/"setup.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        base_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+args.dataset+"-gemm-int8/setup.json")
        base,_=verify_record(base_path)
        verified=pointpillars_gemm_from_setup(base_path,"fp16");del verified
        proof_path=Path("experiments/phase_a_setup/2026-10-07-pp-native-float-deconv-proof/proof.json")
        proof,_=verify_record(proof_path)
        if proof["operator_precision_pairs"]!=15 or proof["weighted_fallbacks"]: raise ValueError("Complete native floating deconv prerequisite proof required")
        for key in ("manifest_path","manifest_sha256","calibration_ids","checkpoint_sha256","config_sha256","dataset_config_sha256","openpcdet_commit"):
            record[key]=base[key]
        record["linked_evidence_sha256"]={str(p):sha256(p) for p in (base_path,proof_path)}
        record["implementation_sha256"]={**base["implementation_sha256"],**{str(p):sha256(p) for p in
            (Path(__file__),Path("src/pipeline/pointpillars_float_backend.py"),Path("src/pipeline/native_float_deconv.py"),
             Path("src/pipeline/native_fp4.py"))}}
        ids=base["calibration_ids"]
        initial_paths=[Path(p) for p in base["blocks"][0]["calibration_input_sha256"]]
        record["input_tensor_sha256"]={str(p):sha256(p) for p in initial_paths}
        if record["input_tensor_sha256"]!=base["blocks"][0]["calibration_input_sha256"]: raise ValueError("Frozen initial tensors changed")
        spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
        original=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
            if args.dataset=="kitti" else PointPillarsNuScenes(Path(base["manifest_path"]),"fp32"))
        for hook in getattr(original,"validation_hooks",()): hook.remove()
        original.validation_hooks=[]
        backbone=original.model.backbone_2d;validate_topology(backbone,args.dataset)
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        with torch.inference_mode():
            for frame,path in zip(ids[:3],initial_paths[:3]):
                raw=original.load_frame(frame) if args.dataset=="kitti" else original.load_calibration_frame(frame)
                actual=original.pfn(original.pillarize(raw))["spatial_features"].float()
                torch.testing.assert_close(actual,torch.from_numpy(np.load(path,allow_pickle=False)).cuda(),rtol=0,atol=0)
                record["producer_checks"].append({"frame":frame,"exact":True,"input_sha256":sha256(path)})
        rows=[{"block":i,"engines":{},"training_inputs":{},"training_outputs":{}} for i in range(3)]
        if args.dataset=="nuscenes": downsample={"engines":{},"training_inputs":{}}
        for precision in record["precisions"]:
            paths=initial_paths;output_paths=[];scales=[]
            for index in range(3):
                bounded();entry=base["blocks"][index];module=backbone.blocks[index]
                directory=args.output/precision/("block_"+str(index));cache=directory/"cache";cache.mkdir(parents=True)
                source=Path(entry["engines"]["int8"]["engine_path"]).parents[2]/"cache"/"block.onnx"
                if sha256(source)!=entry["onnx_sha256"]: raise ValueError("Frozen convolution graph changed")
                onnx=cache/"block.onnx";shutil.copyfile(source,onnx)
                ranges={}
                if precision=="fp8":
                    handles=[]
                    def observe(name):
                        def hook(m,inputs): ranges[name]=max(ranges.get(name,0.),float(inputs[0].abs().max()))
                        return hook
                    for name,m in module.named_modules():
                        if isinstance(m,torch.nn.Conv2d): handles.append(m.register_forward_pre_hook(observe("block."+name)))
                    try:
                        with torch.inference_mode():
                            for path in paths:
                                bounded();module(torch.from_numpy(np.load(path,allow_pickle=False)).cuda().float())
                    finally:
                        for h in handles: h.remove()
                    onnx=export_fp8_qdq(onnx,ranges)
                print(args.dataset,precision,index,"building",flush=True)
                engine,details,path=compile_engine(onnx,precision,paths,cache)
                inspector=directory/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
                coverage=convolution_coverage(details,precision)
                if coverage["native_convolution_layers"]!=(4,6,6)[index] or coverage["fallback_layers"]:
                    raise ValueError("Incomplete native dense weighted coverage")
                rows[index]["engines"][precision]={"engine_path":str(path),"engine_sha256":sha256(path),
                    "inspector_path":str(inspector),"inspector_sha256":sha256(inspector),"coverage":coverage,
                    "onnx_path":str(onnx),"onnx_sha256":sha256(onnx),"activation_absmax":ranges}
                rows[index]["training_inputs"][precision]={str(p):sha256(p) for p in paths}
                new_paths=[];maximum=0.
                with torch.inference_mode():
                    for frame,input_path in zip(ids,paths):
                        bounded();output=engine(torch.from_numpy(np.load(input_path,allow_pickle=False)).cuda().float())
                        if not output.isfinite().all(): raise ValueError("Nonfinite deployed boundary")
                        maximum=max(maximum,float(output.abs().max()))
                        target=cache/("output_"+frame+".npy");np.save(target,output.cpu().numpy());new_paths.append(target)
                rows[index]["training_outputs"][precision]={str(p):sha256(p) for p in new_paths}
                scales.append(max(maximum/448,1e-8));output_paths.append(new_paths);paths=new_paths
                del engine;record["blocks"]=rows;save()
            if args.dataset=="nuscenes":
                paths=output_paths[0];entry=base["downsample"];directory=args.output/precision/"downsample"
                cache=directory/"cache";cache.mkdir(parents=True)
                source=Path(entry["engines"]["int8"]["engine_path"]).parents[2]/"cache"/"block.onnx"
                if sha256(source)!=entry["onnx_sha256"]: raise ValueError("Frozen downsample graph changed")
                onnx=cache/"block.onnx";shutil.copyfile(source,onnx)
                if precision=="fp8": onnx=export_fp8_qdq(onnx,{"block.0":scales[0]*448})
                engine,details,path=compile_engine(onnx,precision,paths,cache)
                inspector=directory/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
                coverage=convolution_coverage(details,precision)
                if coverage["native_convolution_layers"]!=1 or coverage["fallback_layers"]: raise ValueError("Native downsample convolution required")
                downsample["engines"][precision]={"engine_path":str(path),"engine_sha256":sha256(path),
                    "inspector_path":str(inspector),"inspector_sha256":sha256(inspector),"coverage":coverage,
                    "onnx_path":str(onnx),"onnx_sha256":sha256(onnx)}
                downsample["training_inputs"][precision]={str(p):sha256(p) for p in paths}
                record["downsample"]=downsample;del engine
            record["deconv_input_scales"][precision]=scales;save()
        record["status"]="passed";save()
        for precision in record["precisions"]:
            wrapper=pointpillars_float_from_setup(args.output/"setup.json",precision)
            harness=StageHarness(wrapper,"pointpillars","TRT-blocks/native-float-GEMM-deblocks")
            record["pipeline_checks"][precision]=[]
            for frame in ids[:2]:
                bounded();raw=wrapper.load_frame(frame) if args.dataset=="kitti" else wrapper.load_calibration_frame(frame)
                cached,_,n=harness.check_frame(raw);native,_=wrapper.model(wrapper.pillarize(raw))
                for left,right in zip(native,cached["head_nms"]):
                    for key in ("pred_labels","pred_boxes","pred_scores"):
                        torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,atol=0 if key=="pred_labels" else 1e-6)
                harness.remove_diagnostics();validate_predictions(native,len(wrapper.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
                record["pipeline_checks"][precision].append({"frame":frame,"status":"passed",
                    "actual_openpcdet_forward_equivalent":True,"all_stage_ablations_equivalent":True,
                    "isolated_nms_equivalent":True,"diagnostic_hooks_removed":not wrapper.validation_hooks,"detections":n,
                    "numerical_check":harness.validation})
            del wrapper,harness
        record.update(status="passed",elapsed_seconds=time.monotonic()-started,
            claim="Complete nineteen weighted operators inspected native; original OpenPCDet forward/stage checks passed; executed full-backbone instruction proof and full accuracy remain required")
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps({k:record.get(k) for k in ("status","dataset","precisions","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__": raise SystemExit(main())
