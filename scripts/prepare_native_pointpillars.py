"""Build matched PointPillars engines from the frozen 100 training calibration frames."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
import tensorrt as trt
import torch

from scripts.check_backbone_precision import convolution_coverage, export_fp8_qdq
from scripts.run_phase_b import verify_kitti_inputs
from src.data.kitti_manifest import sha256, verify_files
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, check_artifact
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.stage_harness import validate_predictions
from src.pipeline.tensorrt_backbone import BackboneExport, EntropyCalibrator, TensorRTBackbone


def compile_engine(onnx_path,precision,paths,cache):
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger)
    flags=(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) if precision=="fp8" else 0
    network=builder.create_network(flags)
    parser=trt.OnnxParser(network,logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    if precision in ("fp16","bf16","int8"):config.set_flag(trt.BuilderFlag.FP16)
    if precision=="int8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator=EntropyCalibrator(paths);config.int8_calibrator=calibrator
    if precision=="bf16":
        config.set_flag(trt.BuilderFlag.BF16)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            layer=network.get_layer(i)
            if layer.type==trt.LayerType.CONVOLUTION:layer.precision=trt.bfloat16
            elif layer.type==trt.LayerType.DECONVOLUTION:
                layer.precision=trt.float16;layer.set_output_type(0,trt.float16)
    serialized=builder.build_serialized_network(network,config)
    if serialized is None:raise RuntimeError(precision+" engine build failed")
    path=cache/("backbone_"+precision+".engine");path.write_bytes(bytes(serialized))
    adapter=TensorRTBackbone(path)
    details=json.loads(adapter.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    return adapter,details,path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True);cache=args.output/"cache";cache.mkdir()
    spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
    manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json" if args.dataset=="kitti"
                       else "experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json")
    manifest=json.loads(manifest_path.read_text());ids=manifest["roles"]["calibration"]
    if len(ids)!=100 or len(set(ids))!=100 or not set(ids)<=set(manifest["roles"]["controller_train"]):
        raise ValueError("Exactly the frozen 100 unique training calibration identities required")
    for path,expected in ((Path("weights")/spec["checkpoint"],spec["checkpoint_sha256"]),
                          (Path("/opt/OpenPCDet/tools/cfgs")/spec["config"],spec["config_sha256"]),
                          (Path("/opt/OpenPCDet/tools/cfgs/dataset_configs")/spec["dataset_config"],DATASET_CONFIG_HASHES[spec["dataset_config"]])):
        if check_artifact(path,expected)["status"]!="passed":raise ValueError("Pinned artifact changed")
    started=time.monotonic();deadline=started+3.9*3600
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running","pipeline":"pointpillars",
        "dataset":args.dataset,"manifest_sha256":sha256(manifest_path),"frames":[],
        "study_results":False,"gpu":torch.cuda.get_device_name(),"tensorrt":trt.__version__,"engines":{}}
    def save():(args.output/"setup.json").write_text(json.dumps(record,indent=2)+"\n")
    save()
    try:
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if args.dataset=="kitti":
            record["input_integrity"]=verify_kitti_inputs(Path("data/kitti"),manifest)
            # Calibration source files are also independently verified, not just sweep files.
            from src.data.kitti_manifest import frame_paths
            required={p for frame in ids for p in frame_paths(frame)}
            files=[p for p in manifest["files"] if p["path"] in required]
            if len(files)!=400 or verify_files(Path("data/kitti"),files)["status"]!="passed":
                raise ValueError("Calibration files failed integrity")
            pipeline=PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
            load=pipeline.load_frame
        else:
            record["input_integrity"]=verify_files(Path(manifest["root"]),manifest["files"]+manifest["tables"])
            if record["input_integrity"]["status"]!="passed":raise ValueError("nuScenes inputs failed integrity")
            pipeline=PointPillarsNuScenes(manifest_path,"fp32");load=pipeline.load_calibration_frame
        ranges={};hooks=[]
        def observe(name):
            def hook(module,inputs):
                maximum=float(inputs[0].abs().max())
                if not np.isfinite(maximum):raise ValueError("Nonfinite calibration feature")
                ranges[name]=max(ranges.get(name,0.),maximum)
            return hook
        for name,module in pipeline.model.backbone_2d.named_modules():
            if isinstance(module,torch.nn.Conv2d):hooks.append(module.register_forward_pre_hook(observe(name)))
        paths=[]
        with torch.inference_mode():
            for i,frame in enumerate(ids):
                if time.monotonic()>=deadline:raise TimeoutError("Stopped before four hours")
                batch=pipeline.pfn(pipeline.pillarize(load(frame)))
                sample=batch["spatial_features"].float().contiguous()
                if not sample.isfinite().all():raise ValueError("Nonfinite calibration input")
                path=cache/("calibration_"+frame+".npy")
                np.save(path,sample.cpu().numpy());paths.append(path)
                pipeline.model.backbone_2d(dict(batch))
                record["frames"].append(frame)
                if (i+1)%25==0:save();print("Calibrated",i+1,"/100",flush=True)
            for hook in hooks:hook.remove()
            onnx_path=cache/"backbone.onnx"
            torch.onnx.export(BackboneExport(pipeline.model.backbone_2d).eval(),sample,str(onnx_path),
                input_names=["spatial_features"],output_names=["spatial_features_2d"],opset_version=17,dynamo=False)
            # Verify the FP32 export before using any quantized performance path.
            fp32,_,_=compile_engine(onnx_path,"fp32_check",paths,cache)
            reference=pipeline.model.backbone_2d(dict(batch))["spatial_features_2d"]
            torch.testing.assert_close(fp32(sample),reference,rtol=2e-4,atol=2e-4)
            record["fp32_export_check"]="passed";save();del fp32
            for precision in ("fp16","bf16","fp8","int8"):
                tier=args.output/precision;tier.mkdir()
                tier_cache=tier/"cache";tier_cache.mkdir()
                evidence={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"precision_setup",
                    "pipeline":"pointpillars","dataset":args.dataset,"requested_precision":precision,"status":"running",
                    "backend":"tensorrt","checkpoint_sha256":spec["checkpoint_sha256"],"config_sha256":spec["config_sha256"],
                    "dataset_config_sha256":DATASET_CONFIG_HASHES[spec["dataset_config"]],"openpcdet_commit":OPENPCDET_COMMIT,
                    "manifest_sha256":sha256(manifest_path),"data_manifest":str(manifest_path),
                    "gpu":torch.cuda.get_device_name(),"tensorrt":trt.__version__,"latency":"not benchmarked",
                    "accuracy":"not evaluated","calibration":{"ids":ids,"frame_role":"Frozen training calibration",
                        "method":"Training-only per-tensor absmax/448 Q/DQ" if precision=="fp8" else
                                 ("Training-only TensorRT entropy calibration" if precision=="int8" else "No quantization calibration required")},
                    "deconvolution_precision":"fp16","checks":[]}
                try:
                    print("Building",args.dataset,precision,flush=True)
                    model_path=export_fp8_qdq(onnx_path,ranges) if precision=="fp8" else onnx_path
                    engine,details,engine_path=compile_engine(model_path,precision,paths,tier_cache)
                    inspector=tier/("layers_"+precision+".json");inspector.write_text(json.dumps(details,indent=2)+"\n")
                    coverage=convolution_coverage(details,precision)
                    if not coverage["native_convolution_layers"]:raise ValueError("No native weighted coverage")
                    for frame in ids[:3]:
                        batch=pipeline.pfn(pipeline.pillarize(load(frame)))
                        original=pipeline.model.backbone_2d(dict(batch))["spatial_features_2d"]
                        output=engine(batch["spatial_features"].float().contiguous())
                        if output.shape!=original.shape or not output.isfinite().all():raise ValueError("Invalid engine output")
                        predictions=pipeline.head_nms({**batch,"spatial_features_2d":output})
                        validate_predictions(predictions,len(pipeline.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
                        evidence["checks"].append({"frame":frame,"finite":True,"finite_predictions":True,
                            "relative_l2_vs_pytorch_fp32":float((output-original).norm()/original.norm())})
                    evidence.update(status="passed",coverage=coverage,engine_sha256=sha256(engine_path),
                        inspector_sha256=sha256(inspector),onnx_sha256=sha256(model_path),
                        execution={"finite":True,"finite_predictions":True},
                        claim="Inspected native weighted coverage; FP16 transposed-convolution fallbacks disclosed")
                    record["engines"][precision]="passed"
                    del engine;torch.cuda.empty_cache()
                except Exception as exc:
                    evidence.update(status="blocked",error=str(exc));record["engines"][precision]="blocked"
                    (tier/"error.log").write_text(traceback.format_exc())
                (tier/"precision.json").write_text(json.dumps(evidence,indent=2)+"\n");save()
        record.update(status="passed" if all(v=="passed" for v in record["engines"].values()) else "blocked",
                      elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error=str(exc));(args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps(record["engines"],indent=2),flush=True)
    return 0 if record["status"]=="passed" else 2

if __name__=="__main__":
    raise SystemExit(main())
