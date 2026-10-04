"""Build and execute PointPillars BF16/FP8 setup engines; no latency/accuracy claims."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from scripts.check_phase_a import verify_manifest
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.tensorrt_backbone import BackboneExport, TensorRTBackbone


def convolution_coverage(details, precision="bf16"):
    layers = [layer for layer in details.get("Layers", [])
              if "convolution" in str(layer.get("LayerType", "")).lower()
              or str(layer.get("LayerType", "")).lower() == "correlation"]
    native, fallback = [], []
    for layer in layers:
        # Require native input format on a weighted kernel, not an API enum or conversion.
        inputs = layer.get("Inputs", [])
        formats = [str(tensor.get("Format/Datatype", "")).lower() for tensor in inputs]
        tokens = {"fp16": ("fp16", "float16", "half"), "bf16": ("bfloat16", "bf16"),
                  "fp8": ("fp8", "float8", "e4m3"), "int8": ("int8",),
                  "fp4": ("fp4", "e2m1"), "int4": ("int4",)}[precision]
        is_native = any(any(token in value for token in tokens) for value in formats)
        (native if is_native else fallback).append(layer.get("Name", "unnamed"))
    return {"convolution_layers": len(layers), precision + "_convolution_layers": len(native), "native_convolution_layers": len(native),
            precision + "_layers": native, "fallback_layers": fallback}



def calibration_ranges(pipeline, frame_ids):
    ranges = {}
    handles = []
    def observe(name):
        def hook(module, inputs):
            ranges[name] = max(ranges.get(name, 0), float(inputs[0].abs().max()))
        return hook
    for name, module in pipeline.model.backbone_2d.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_pre_hook(observe(name)))
    try:
        for frame in frame_ids:
            batch = pipeline.pfn(pipeline.pillarize(pipeline.load_frame(frame)))
            pipeline.model.backbone_2d(batch)
    finally:
        for handle in handles:
            handle.remove()
    return ranges


def export_fp8_qdq(onnx_path, ranges):
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    model = onnx.load(onnx_path)
    initializers = {item.name: item for item in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            nodes.append(node)
            continue
        names = [name for name in ranges if node.name.endswith("/" + name + "/Conv")]
        if len(names) != 1 or node.input[1] not in initializers:
            raise ValueError("No unique calibration/static weights for " + node.name)
        weights = numpy_helper.to_array(initializers[node.input[1]])
        scales = (max(ranges[names[0]] / 448.0, 1e-12),
                  max(float(np.abs(weights).max()) / 448.0, 1e-12))
        for index, scale in enumerate(scales):
            prefix = node.name + ("_activation" if index == 0 else "_weight")
            scale_name, zero_name = prefix + "_scale", prefix + "_zero"
            model.graph.initializer.extend([
                numpy_helper.from_array(np.array(scale, dtype=np.float32), name=scale_name),
                helper.make_tensor(zero_name, TensorProto.FLOAT8E4M3FN, [], b"\x00", raw=True)])
            nodes.extend([
                helper.make_node("QuantizeLinear", [node.input[index], scale_name, zero_name],
                                 [prefix + "_quantized"], name=prefix + "_q", saturate=1),
                helper.make_node("DequantizeLinear", [prefix + "_quantized", scale_name, zero_name],
                                 [prefix + "_dequantized"], name=prefix + "_dq")])
            node.input[index] = prefix + "_dequantized"
        nodes.append(node)
    # Explicit FP16 compute between Q/DQ pairs enables strongly typed FP8 fusion;
    # preserve the pilot adapter's FP32 boundary tensors with casts.
    for tensor in model.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT:
            converted = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), tensor.name)
            tensor.CopyFrom(converted)
    for node in nodes:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                converted = numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float16), attr.t.name)
                attr.t.CopyFrom(converted)
    input_name = model.graph.input[0].name
    output_name = model.graph.output[0].name
    for node in nodes:
        for i, value in enumerate(node.input):
            if value == input_name:
                node.input[i] = input_name + "_fp16"
            elif value == output_name:
                node.input[i] = output_name + "_fp16"
        for i, value in enumerate(node.output):
            if value == output_name:
                node.output[i] = output_name + "_fp16"
    for value in model.graph.value_info:
        if value.type.tensor_type.elem_type == TensorProto.FLOAT:
            value.type.tensor_type.elem_type = TensorProto.FLOAT16
    nodes.insert(0, helper.make_node("Cast", [input_name], [input_name + "_fp16"],
                                    name="fp32_to_fp16_boundary", to=TensorProto.FLOAT16))
    nodes.append(helper.make_node("Cast", [output_name + "_fp16"], [output_name],
                                  name="fp16_to_fp32_boundary", to=TensorProto.FLOAT))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    for opset in model.opset_import:
        if opset.domain == "":
            opset.version = 19
    onnx.checker.check_model(model)
    path = onnx_path.with_name("backbone_fp8.onnx")
    onnx.save(model, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deconvolution-precision", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    provenance = verify_manifest(manifest, args.root, Path("weights/pointpillar.pth"))
    if provenance["status"] != "passed":
        raise ValueError("Pilot input provenance failed")
    args.output.mkdir(parents=True)
    cache = args.output / "cache"
    cache.mkdir()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "precision_setup", "pipeline": "pointpillars", "dataset": "kitti",
              "requested_precision": args.precision, "backend": "tensorrt", "status": "blocked",
              "deconvolution_precision": args.deconvolution_precision,
              "tensorrt": trt.__version__, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
              "checkpoint_sha256": manifest["checkpoint"]["sha256"],
              "openpcdet_commit": manifest["openpcdet_commit"],
              "config_sha256": hashlib.sha256(Path("/opt/OpenPCDet/tools/cfgs/kitti_models/pointpillar.yaml").read_bytes()).hexdigest(),
              "dataset_config_sha256": hashlib.sha256(Path("/opt/OpenPCDet/tools/cfgs/dataset_configs/kitti_dataset.yaml").read_bytes()).hexdigest(),
              "frame": manifest["calibration_ids"][0], "frame_role": "pilot training/calibration",
              "latency": "not benchmarked", "accuracy": "not evaluated",
              "native_fp4": "not tested; remains unverified"}
    try:
        torch.manual_seed(7331)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipeline = PointPillarsPilot(args.root.resolve(), Path("weights/pointpillar.pth").resolve())
        with torch.inference_mode():
            batch = pipeline.pfn(pipeline.pillarize(pipeline.load_frame(record["frame"])))
            sample = batch["spatial_features"].float().contiguous()
            reference = pipeline.model.backbone_2d(dict(batch))["spatial_features_2d"]
            onnx_path = cache / "backbone.onnx"
            torch.onnx.export(BackboneExport(pipeline.model.backbone_2d).eval(), sample,
                              str(onnx_path), input_names=["spatial_features"],
                              output_names=["spatial_features_2d"], opset_version=17, dynamo=False)
            record["float_onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            if args.precision == "fp8":
                if args.deconvolution_precision != "fp16":
                    raise ValueError("FP8 setup keeps transposed convolutions in FP16")
                ranges = calibration_ranges(pipeline, manifest["calibration_ids"])
                record["calibration"] = {"ids": manifest["calibration_ids"], "method": "Training-only per-tensor absmax / 448, ONNX opset-19 FP8 Q/DQ", "ranges": ranges}
                onnx_path = export_fp8_qdq(onnx_path, ranges)
            record["onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if args.precision == "fp8" else 0)
            onnx_parser = trt.OnnxParser(network, logger)
            if not onnx_parser.parse(onnx_path.read_bytes()):
                raise RuntimeError("\n".join(str(onnx_parser.get_error(i))
                                            for i in range(onnx_parser.num_errors)))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            if args.precision == "bf16":
                config.set_flag(trt.BuilderFlag.FP16)
                config.set_flag(trt.BuilderFlag.BF16)
                config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            config.clear_flag(trt.BuilderFlag.TF32)
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if layer.type == trt.LayerType.CONVOLUTION and args.precision == "bf16":
                    layer.precision = trt.bfloat16
                elif layer.type == trt.LayerType.DECONVOLUTION and args.precision == "bf16":
                    layer.precision = trt.float16 if args.deconvolution_precision == "fp16" else trt.bfloat16
                    if args.deconvolution_precision == "fp16":
                        layer.set_output_type(0, trt.float16)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError(args.precision.upper() + " engine build failed")
            engine_path = cache / ("backbone_" + args.precision + ".engine")
            engine_path.write_bytes(bytes(serialized))
            engine = TensorRTBackbone(engine_path)
            inspector = engine.engine.create_engine_inspector()
            details = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
            (args.output / ("layers_" + args.precision + ".json")).write_text(json.dumps(details, indent=2) + "\n")
            record["inspector_sha256"] = hashlib.sha256((args.output / ("layers_" + args.precision + ".json")).read_bytes()).hexdigest()
            record["coverage"] = convolution_coverage(details, args.precision)
            output = engine(sample)
            predictions = pipeline.head_nms({**batch, "spatial_features_2d": output})[0]
            torch.cuda.synchronize()
            record["execution"] = {
                "input_shape": list(sample.shape), "output_shape": list(output.shape),
                "finite": bool(torch.isfinite(output).all()),
                "relative_l2_vs_pytorch_fp32": float((output - reference).norm() / reference.norm()),
                "detections": len(predictions["pred_scores"]),
                "finite_predictions": all(bool(torch.isfinite(predictions[k]).all())
                                          for k in ("pred_boxes", "pred_scores")),
            }
            record["engine_sha256"] = hashlib.sha256(engine_path.read_bytes()).hexdigest()
            if output.shape != reference.shape or not record["execution"]["finite"]:
                raise ValueError("Invalid backbone output")
            if not record["execution"]["finite_predictions"]:
                raise ValueError("Nonfinite predictions")
            if record["coverage"]["native_convolution_layers"] == 0:
                raise RuntimeError("No inspected native " + args.precision + " convolution; refusing to label a fallback as native")
            record["status"] = "passed"
            record["claim"] = "Executed TensorRT engine with inspected " + args.precision.upper() + " convolution coverage; other operations include floating-point fallbacks"
    except Exception as exc:
        record["error"] = str(exc)
    (args.output / "precision.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    if record["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
