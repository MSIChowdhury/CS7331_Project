"""Complete SECOND weighted INT8 execution without transposed-conv fallbacks.

Build two matched FP16/INT8 TRT blocks on the frozen sparse-producer inputs,
then execute non-overlapping deconvolutions using signed INT8 GEMM/INT32
accumulation. This is setup evidence, not a Phase B measurement.
"""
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
from src.data.kitti_manifest import sha256
from src.pipeline.second import SecondKitti
from src.pipeline.second_gemm_backend import BlockExport, DenseGemmBackend
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse-setup",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "pipeline":"second","dataset":"kitti","study_results":False,"phase_b_ready":False,
        "native_backbone_precision_verified":False,"accuracy":"not evaluated","latency":"not benchmarked",
        "blocks":[],"native_weighted_operator_count":26,"total_weighted_operator_count":26,
        "weighted_fallbacks":[],"normalization":"Sparse and deblock normalization FP32; TRT block inference BN folded into convolution",
        "deconv_recipe":"Signed symmetric W8A8, per-matrix-column weight scales, FP32 output, INT32 accumulator",
        "deconv_checks":[]}
    def save():
        (args.output/"setup.json").write_text(json.dumps(record,indent=2)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600:
            raise TimeoutError("Stopped before four hours")
    save()
    try:
        prior=json.loads(args.sparse_setup.read_text())
        if prior["status"]!="passed" or prior["native_sparse_layer_count"]!=12 or not prior["auditor_removed"]:
            raise ValueError("All twelve audited sparse layers required")
        for name,expected in prior["implementation_sha256"].items():
            if sha256(Path(name))!=expected:
                raise ValueError("Sparse setup source changed: "+name)
        manifest=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
        roles=json.loads(manifest.read_text())["roles"]
        ids=prior["calibration_ids"]
        if ids!=roles["calibration"] or sha256(manifest)!=prior["manifest_sha256"]:
            raise ValueError("Frozen calibration changed")
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        original=SecondKitti(Path("data/kitti").resolve(),"fp32")
        record.update(checkpoint_sha256=sha256(original.checkpoint),manifest_sha256=sha256(manifest),
            calibration_ids=ids,sparse_ranges=prior["calibration_ranges"],
            linked_evidence_sha256={str(args.sparse_setup):sha256(args.sparse_setup)},
            gpu=torch.cuda.get_device_name(),
            implementation_sha256={str(path):sha256(path) for path in (
                Path(__file__),Path("src/pipeline/second_gemm_backend.py"),Path("src/pipeline/nonoverlap_deconv.py"),
                Path("src/pipeline/padded_sparse_int8.py"),Path("src/pipeline/second.py"),
                Path("src/pipeline/tensorrt_backbone.py"),Path("scripts/prepare_native_pointpillars.py"),
                Path("scripts/check_backbone_precision.py"))})
        paths=[args.sparse_setup.parent/"cache"/("calibration_"+frame+".npy") for frame in ids]
        if {path.name:sha256(path) for path in paths}!=prior["dense_calibration"]["input_sha256"]:
            raise ValueError("Frozen sparse-producer tensors changed")
        record["input_tensor_sha256"]={str(path):sha256(path) for path in paths}
        engines={"fp16":[],"int8":[]}
        deconv_max=[]
        with torch.inference_mode():
            for i,block in enumerate(original.model.backbone_2d.blocks):
                bounded()
                directory=args.output/("block_"+str(i))
                directory.mkdir()
                cache=directory/"cache"
                cache.mkdir()
                sample=torch.from_numpy(np.load(paths[0])).cuda()
                onnx_path=cache/"block.onnx"
                torch.onnx.export(BlockExport(block).eval(),sample,str(onnx_path),
                    input_names=["spatial_features"],output_names=["spatial_features_2d"],opset_version=17,dynamo=False)
                fp32,_,_=compile_engine(onnx_path,"fp32_check",paths,cache)
                torch.testing.assert_close(fp32(sample),block(sample),rtol=2e-4,atol=2e-4)
                del fp32
                row={"block":i,"fp32_export_check":"passed","onnx_sha256":sha256(onnx_path),"engines":{}}
                for precision in ("fp16","int8"):
                    bounded()
                    tier=directory/precision
                    tier.mkdir()
                    tier_cache=tier/"cache"
                    tier_cache.mkdir()
                    print("Building SECOND block",i,precision,flush=True)
                    engine,details,engine_path=compile_engine(onnx_path,precision,paths,tier_cache)
                    inspector=tier/"layers.json"
                    inspector.write_text(json.dumps(details,indent=2)+"\n")
                    coverage=convolution_coverage(details,precision)
                    if coverage["native_convolution_layers"]!=6 or coverage["fallback_layers"]:
                        raise ValueError("Block lacks complete requested weighted coverage")
                    row["engines"][precision]={"engine_path":str(engine_path),"engine_sha256":sha256(engine_path),
                        "inspector_path":str(inspector),"inspector_sha256":sha256(inspector),"coverage":coverage}
                    engines[precision].append(engine)
                record["blocks"].append(row)
                next_paths=[]
                maximum=0.
                for frame,path in zip(ids,paths):
                    bounded()
                    value=torch.from_numpy(np.load(path)).cuda()
                    output=engines["int8"][-1](value)
                    maximum=max(maximum,float(output.abs().max()))
                    outpath=cache/("output_"+frame+".npy")
                    np.save(outpath,output.cpu().numpy())
                    next_paths.append(outpath)
                deconv_max.append(maximum)
                row["calibration_input_sha256"]={str(path):sha256(path) for path in paths}
                row["int8_training_output_sha256"]={str(path):sha256(path) for path in next_paths}
                paths=next_paths
                save()
            scales=[max(value/127,1e-8) for value in deconv_max]
            record["deconv_input_scales"]=scales
            for i,deblock in enumerate(original.model.backbone_2d.deblocks):
                adapter=NonOverlapDeconv(deblock[0],"int8",scales[i],"deblocks."+str(i)+".0")
                input_directory=args.output/("block_"+str(i))/"cache"
                for frame in ids[:3]:
                    value=torch.from_numpy(np.load(input_directory/("output_"+frame+".npy"))).cuda()
                    output=adapter(value)
                    reference=adapter.quantized_reference(value)
                    # Independent operator, identical frozen quantization. Fixed tolerance declared in script.
                    torch.testing.assert_close(output,reference,rtol=1e-5,atol=1e-4)
                    record["deconv_checks"].append({"block":i,"frame":frame,"status":"passed",
                        "weighted_input_dtype":"torch.int8","weight_dtype":str(adapter.weight.dtype),
                        "accumulator_dtype":"torch.int32","output_dtype":str(output.dtype),
                        "max_abs_vs_quantized_reference":float((output-reference).abs().max()),
                        "shape":list(output.shape)})
            record.update(status="passed",elapsed_seconds=time.monotonic()-started,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            save()
            # Construct the exact deployment wrappers, checking all saved hashes.
            from src.pipeline.second_gemm_backend import SecondGemmBackend
            record["pipeline_checks"]={}
            for precision in ("fp16","int8"):
                wrapper=SecondGemmBackend(Path("data/kitti").resolve(),precision,args.output/"setup.json")
                from src.pipeline.stage_harness import validate_predictions
                record["pipeline_checks"][precision]=[]
                for frame in ids[:3]:
                    bounded()
                    predictions=wrapper.run(wrapper.load_frame(frame))
                    validate_predictions(predictions,len(wrapper.config.CLASS_NAMES))
                    record["pipeline_checks"][precision].append({"frame":frame,"status":"passed",
                        "finite_predictions":True,"detections":len(predictions[0]["pred_scores"])})
                del wrapper
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)},
                      elapsed_seconds=time.monotonic()-started)
        (args.output/"error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status","native_weighted_operator_count","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
