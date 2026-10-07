"""Training-only reconstruction of PointPillars convolution quantization.

Rebuild entropy scales in a private cache; compare to frozen native engines.
FP32 Q/DQ emulation and substitutions are diagnostics, never deployment or
native-throughput evidence. No held-out labels, AP, recipe selection or training.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
import traceback
import numpy as np
import onnx
from onnx import numpy_helper
import tensorrt as trt
import torch
import torch.nn.functional as F
from scripts.diagnose_int8_calibration import diagnostic_ids
from src.data.kitti_manifest import sha256, verify_files, frame_paths
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.quantization_diagnostics import feature_metrics, quantization_metrics
from src.pipeline.tensorrt_backbone import EntropyCalibrator, TensorRTBackbone
from src.pipeline.int8_calibration import read_calibration_scales


class RecordingEntropy(EntropyCalibrator):
    def __init__(self, paths, cache_path):
        super().__init__(paths)
        self.cache_path = cache_path
        self.batches = 0

    def get_batch(self, names):
        result = super().get_batch(names)
        if result is not None:
            self.batches += 1
        return result

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))


def qdq(value, scale):
    return (value / scale).round().clamp(-128, 127) * scale


def rebuild(onnx_path, paths, directory):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise ValueError("ONNX parsing failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    calibration = RecordingEntropy(paths, directory / "calibration.cache")
    config.int8_calibrator = calibration
    result = builder.build_serialized_network(network, config)
    if result is None or calibration.batches != 100:
        raise ValueError("Complete original 100-frame entropy calibration required")
    path = directory / "reconstructed.engine"
    path.write_bytes(bytes(result))
    engine = TensorRTBackbone(path)
    inspector = json.loads(engine.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    (directory / "layers.json").write_text(json.dumps(inspector, indent=2) + "\n")
    return engine, read_calibration_scales(calibration.cache_path), inspector


def folded_layers(onnx_path, scales):
    model = onnx.load(onnx_path)
    tensors = {x.name: torch.from_numpy(numpy_helper.to_array(x).copy()).cuda().float()
               for x in model.graph.initializer}
    convolutions = [n for n in model.graph.node if n.op_type == "Conv"]
    relus = [n for n in model.graph.node if n.op_type == "Relu"]
    if len(convolutions) != len(relus):
        raise ValueError("Pinned fused Conv/BN/ReLU graph required")
    layers = []
    for i, (conv, relu) in enumerate(zip(convolutions, relus)):
        if relu.input[0] != conv.output[0]:
            raise ValueError("Expected direct Conv/ReLU pair")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in conv.attribute}
        weight = tensors[conv.input[1]]
        ws = weight.abs().flatten(1).amax(1).clamp_min(1e-30).reshape(-1,1,1,1) / 127
        quantized_weight = qdq(weight, ws)
        name = conv.input[0]
        if name not in scales and i == 0:
            name = "spatial_features"
        if name not in scales:
            raise ValueError("Missing actual entropy input scale: " + name)
        layers.append({"name": conv.name, "relu_tensor": relu.output[0],
                       "input_tensor": name, "input_scale": scales[name],
                       "weight": weight, "quantized_weight": quantized_weight,
                       "weight_metrics": feature_metrics(quantized_weight, weight),
                       "bias": tensors[conv.input[2]], "stride": tuple(attrs["strides"]),
                       "padding": (1,1) if i == 0 and conv.input[0].endswith("/Pad_output_0") else tuple(attrs["pads"][:2]),
                       "dilation": tuple(attrs["dilations"]), "groups": attrs.get("group",1)})
    return layers


def convolution(value, layer, quantize_weight):
    return F.conv2d(value, layer["quantized_weight"] if quantize_weight else layer["weight"],
                    layer["bias"], layer["stride"], layer["padding"],
                    layer["dilation"], layer["groups"]).relu()


def trace(value, layers, activation=True, weight=True, restore_input=None, restore_weight=None):
    outputs = []
    for i, layer in enumerate(layers):
        inputs = qdq(value, layer["input_scale"]) if activation and i != restore_input else value
        value = convolution(inputs, layer, weight and i != restore_weight)
        outputs.append(value)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("kitti","nuscenes"), required=True)
    p.add_argument("--component", choices=("block_0","block_1","block_2","downsample"), default="block_0")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cache = args.output / "cache"
    cache.mkdir()
    started = time.monotonic()
    record = {"status":"running", "timestamp_utc":datetime.now(timezone.utc).isoformat(),
              "pipeline":"pointpillars", "dataset":args.dataset, "component":args.component,
              "study_results":False, "held_out_feedback_used":False, "recipe_selected":False,
              "production_changed":False, "emulation":"FP32 folded convolutions with diagnostic Q/DQ; not native throughput",
              "script_sha256":sha256(Path(__file__)), "frames":[]}
    def save():
        (args.output / "diagnosis.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    def bounded():
        if time.monotonic() - started > 3.8 * 3600:
            raise TimeoutError("Stopped before four hours")
    save()
    try:
        setup_path = Path("experiments/phase_a_setup/2026-10-05-pp-"+args.dataset+"-gemm-int8/setup.json")
        setup = json.loads(setup_path.read_text())
        manifest_path = Path(setup["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        ids = diagnostic_ids(manifest)
        prior_path = Path("experiments/phase_a_setup/2026-10-06-pp-"+args.dataset+"-int8-drift/diagnosis.json")
        prior = json.loads(prior_path.read_text())
        if prior["status"] != "passed" or prior["diagnostic_frame_ids"] != ids or prior["manifest_sha256"] != sha256(manifest_path):
            raise ValueError("Existing frozen diagnostic identities required")
        files = manifest["files"] + manifest["tables"] if args.dataset == "nuscenes" else [
            r for r in manifest["files"] if r["path"] in {p for frame in ids for p in frame_paths(frame)}]
        if args.dataset == "kitti" and len(files) != 4 * len(ids):
            raise ValueError("Incomplete raw-input manifest")
        integrity = verify_files(Path(manifest["root"]), files)
        if integrity["status"] != "passed":
            raise ValueError("Diagnostic input integrity failed")
        spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_"+args.dataset)
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        original = (PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
                    if args.dataset == "kitti" else PointPillarsNuScenes(manifest_path,"fp32"))
        for hook in getattr(original,"validation_hooks",()):
            hook.remove()
        original.validation_hooks = []
        candidate = pointpillars_gemm_from_setup(setup_path,"int8").model.backbone_2d
        index = int(args.component[-1]) if args.component.startswith("block_") else None
        if index is None and args.dataset != "nuscenes":
            raise ValueError("Downsample only exists on nuScenes")
        entry = setup["blocks"][index] if index is not None else setup["downsample"]
        existing_path = Path(entry["engines"]["int8"]["engine_path"])
        directory = existing_path.parents[2]
        onnx_path = directory / "cache" / "block.onnx"
        if sha256(onnx_path) != entry["onnx_sha256"]:
            raise ValueError("Frozen ONNX changed")
        input_hashes = entry["calibration_input_sha256"]
        paths = [Path(name) for name in input_hashes]
        if len(paths) != 100 or any(sha256(path) != input_hashes[str(path)] for path in paths):
            raise ValueError("Frozen calibration tensors changed")
        record.update(setup_sha256=sha256(setup_path), manifest_sha256=sha256(manifest_path),
                      prior_diagnostic_sha256=sha256(prior_path), diagnostic_frame_ids=ids,
                      frame_role="Frozen controller_train diagnostic; disjoint from calibration and held-out roles",
                      input_integrity=integrity, onnx_sha256=sha256(onnx_path),
                      original_engine_sha256=sha256(existing_path),
                      calibration_inputs_sha256=input_hashes, calibration_ids=setup["calibration_ids"])
        print("Reconstructing entropy scales", args.dataset, args.component, flush=True)
        reconstructed, scales, inspector = rebuild(onnx_path,paths,cache)
        native = candidate.engines[index] if index is not None else candidate.downsample
        original_inspector = json.loads(Path(entry["engines"]["int8"]["inspector_path"]).read_text())
        def weighted_formats(info):
            return [(l["Name"],l["Weights"]["Type"],[x["Format/Datatype"] for x in l["Inputs"]])
                    for l in info["Layers"] if l.get("ParameterType") == "Convolution"]
        if weighted_formats(inspector) != weighted_formats(original_inspector):
            raise ValueError("Reconstruction changed weighted formats/operator coverage")
        layers = folded_layers(onnx_path,scales)
        record.update(entropy_scales=scales, calibration_cache_sha256=sha256(cache/"calibration.cache"),
                      reconstructed_engine_sha256=sha256(cache/"reconstructed.engine"),
                      same_weighted_formats=True,
                      layers=[{k:v for k,v in l.items() if k in ("name","input_tensor","input_scale","relu_tensor","weight_metrics")}
                              for l in layers])
        save()
        rows=[]
        with torch.inference_mode():
            for fi,frame in enumerate(ids):
                bounded()
                raw = original.load_frame(frame) if args.dataset == "kitti" else original.load_training_frame(frame)
                batch = original.pfn(original.pillarize(raw))
                if any(k.startswith("gt_") for k in batch):
                    raise ValueError("Labels entered diagnostic")
                value = batch["spatial_features"].float()
                # For later blocks/branch, use actual frozen deployed upstream outputs.
                if index is not None:
                    for i in range(index):
                        value = candidate.engines[i](value)
                    reference = original.model.backbone_2d.blocks[index](value)
                else:
                    value = candidate.engines[0](value)
                    reference = original.model.backbone_2d.deblocks[0](value)
                native_output = native(value).clone()
                rebuilt_output = reconstructed(value).clone()
                row={"frame":frame, "metrics":{},"layers":[]}
                def compare(name,a,b):
                    result=feature_metrics(a,b)
                    row["metrics"][name]=result
                    rows.append({"pipeline":"pointpillars","dataset":args.dataset,"component":args.component,
                                 "frame_role":"training_diagnostic","frame":frame,"comparison":name,
                                 **{k:v for k,v in result.items() if k not in ("shape","finite")}})
                    return result
                agreement=compare("reconstructed_vs_frozen",rebuilt_output,native_output)
                if agreement["relative_l2"] > 0.001:
                    raise ValueError("Reconstructed engine fails frozen-output agreement")
                float_trace=trace(value,layers,False,False)
                torch.testing.assert_close(float_trace[-1],reference,rtol=2e-4,atol=2e-4)
                emulated=trace(value,layers)
                compare("native_vs_fp32",native_output,reference)
                compare("emulated_vs_native",emulated[-1],native_output)
                compare("emulated_vs_fp32",emulated[-1],reference)
                compare("activation_only_vs_fp32",trace(value,layers,True,False)[-1],reference)
                compare("weight_only_vs_fp32",trace(value,layers,False,True)[-1],reference)
                for i,layer in enumerate(layers):
                    ref_input=value if i==0 else float_trace[i-1]
                    quantized=qdq(ref_input,layer["input_scale"])
                    q=quantization_metrics(ref_input,layer["input_scale"])
                    q["negative_endpoint_minus128"]=True
                    q["quantized_feature_error"]=feature_metrics(quantized,ref_input)
                    q["erased_nonzero_energy_fraction"]=float((ref_input * ((ref_input != 0)&(quantized==0))).square().sum()/ref_input.square().sum().clamp_min(1e-30))
                    channel_max=ref_input.abs().flatten(2).amax(2).flatten()
                    q["channels_with_absmax_below_half_scale"]=int((channel_max < layer["input_scale"]/2).sum())
                    q["channel_count"]=len(channel_max)
                    local={}
                    for name,qi,qw in (("activation_only",True,False),("weight_only",False,True),("combined",True,True)):
                        local[name]=compare("layer_"+str(i)+"/local_"+name,
                                            convolution(quantized if qi else ref_input,layer,qw),float_trace[i])
                    compare("layer_"+str(i)+"/propagated",emulated[i],float_trace[i])
                    compare("restore_activation_"+str(i)+"/final",trace(value,layers,True,True,restore_input=i)[-1],reference)
                    compare("restore_weight_"+str(i)+"/final",trace(value,layers,True,True,restore_weight=i)[-1],reference)
                    row["layers"].append({"index":i,"input_quantization":q,"local":local})
                record["frames"].append(row)
                if (fi+1)%8==0:
                    print(args.dataset,args.component,fi+1,"/",len(ids),flush=True)
                    save()
        summary={}
        for name in record["frames"][0]["metrics"]:
            summary[name]={}
            for metric in ("relative_l2","cosine","norm_ratio"):
                values=[r["metrics"][name][metric] for r in record["frames"] if r["metrics"][name][metric] is not None]
                summary[name][metric]={"mean":statistics.mean(values),"std":statistics.pstdev(values),"count":len(values)}
        qsummary=[]
        for i in range(len(layers)):
            item={}
            for key in ("clipped_fraction","nonzero_rounded_to_zero_fraction","erased_nonzero_energy_fraction","channels_with_absmax_below_half_scale"):
                values=[r["layers"][i]["input_quantization"][key] for r in record["frames"]]
                item[key]={"mean":statistics.mean(values),"std":statistics.pstdev(values)}
            qsummary.append(item)
        csv_path=args.output/"layer_drift.csv"
        with csv_path.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        record.update(status="passed",summary=summary,quantization_summary=qsummary,
                      folded_fp32_equivalence="passed on all 32 frames",
                      elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat(),
                      csv_sha256=sha256(csv_path))
    except Exception as exc:
        record.update(status="failed",error={"type":type(exc).__name__,"message":str(exc)},
                      elapsed_seconds=time.monotonic()-started)
        (args.output/"error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status","dataset","component","elapsed_seconds","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
