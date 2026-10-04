"""Audit TensorRT weighted-kernel precision with synthetic inputs, not study timings."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, check_artifact


class AuditLogger(trt.ILogger):
    def __init__(self):
        super().__init__()
        self.messages = []

    def log(self, severity, message):
        self.messages.append({"severity": str(severity), "message": message})


def weighted_kernel_evidence(details, precision):
    tokens = {"fp16": ("half", "float16", "fp16"), "fp8": ("fp8", "float8", "e4m3"),
              "fp4": ("fp4", "float4", "e2m1")}
    kernels = []
    for layer in details.get("Layers", []):
        kind = str(layer.get("LayerType", "")).lower()
        if not any(value in kind for value in ("convolution", "correlation", "gemm")):
            continue
        inputs = [str(value.get("Format/Datatype", "")).lower()
                  for value in layer.get("Inputs", [])]
        tactic = str(layer.get("TacticName", ""))
        kernels.append({
            "name": layer.get("Name"), "layer_type": layer.get("LayerType"),
            "input_formats": inputs, "tactic": tactic,
            "requested_type_input": any(any(token in fmt for token in tokens[precision])
                                        for fmt in inputs),
        })
    return {"weighted_kernel_count": len(kernels),
            "requested_type_weighted_input_count": sum(k["requested_type_input"] for k in kernels),
            "kernels": kernels,
            "caution": "Typed weighted-kernel inputs prove coverage, not accumulator dtype or speedup."}


def build_probe(precision, operator, conv_weights, cache):
    logger = AuditLogger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    record = {"requested_precision": precision, "operator": operator,
              "engine_built": False, "execution_finite": False,
              "native_weighted_path_observed": False}
    try:
        input_shape = (32, 64) if operator == "gemm" else (1, 64, 16, 16)
        weights = (np.random.default_rng(7331).normal(0, .05, (64, 64)).astype(np.float16)
                   if operator == "gemm" else conv_weights.astype(np.float16))
        input_tensor = network.add_input("input", trt.float16, input_shape)
        weight_tensor = network.add_constant(weights.shape, weights).get_output(0)

        def qdq(tensor):
            if precision == "fp16":
                return tensor
            original = tuple(tensor.shape)
            if precision == "fp4":
                # Block Q/DQ accepts rank <=3. Flatten and restore the CNN
                # tensors; preserve Conv semantics, without implementing GEMM convolution.
                if len(original) > 3:
                    reshape = network.add_shuffle(tensor)
                    reshape.reshape_dims = (original[0], int(np.prod(original[1:])))
                    tensor = reshape.get_output(0)
                shape = tuple(tensor.shape)
                scale_shape = shape[:-1] + (shape[-1] // 16,)
                scales = np.full(scale_shape, .05, dtype=np.float16)
                axis = len(shape) - 1
            else:
                scales = np.array(.01, dtype=np.float16)
                axis = 0
            scale = network.add_constant(scales.shape, scales).get_output(0)
            dtype = trt.fp4 if precision == "fp4" else trt.fp8
            quantize = network.add_quantize(tensor, scale, dtype)
            quantize.axis = axis
            dequantize = network.add_dequantize(quantize.get_output(0), scale, trt.float16)
            dequantize.axis = axis
            output = dequantize.get_output(0)
            if precision == "fp4" and len(original) > 3:
                reshape = network.add_shuffle(output)
                reshape.reshape_dims = original
                output = reshape.get_output(0)
            return output

        data, weight_tensor = qdq(input_tensor), qdq(weight_tensor)
        if operator == "gemm":
            layer = network.add_matrix_multiply(data, trt.MatrixOperation.NONE,
                                                weight_tensor, trt.MatrixOperation.TRANSPOSE)
        else:
            layer = network.add_convolution_nd(data, 64, (3, 3), trt.Weights())
            layer.set_input(1, weight_tensor)
            layer.padding_nd = (1, 1)
        layer.name = operator + "_weighted"
        output = layer.get_output(0)
        output.name = "output"
        network.mark_output(output)
        serialized = builder.build_serialized_network(network, config)
        record["engine_built"] = serialized is not None
        if serialized is None:
            raise RuntimeError("Engine build failed; no precision claim made")
        engine_path = cache / (operator + "_" + precision + ".engine")
        engine_path.write_bytes(bytes(serialized))
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        details = json.loads(engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON))
        record["layers"] = details
        record["coverage"] = weighted_kernel_evidence(details, precision)
        context = engine.create_execution_context()
        value = torch.randn(input_shape, device="cuda", dtype=torch.float16)
        destination = torch.empty(tuple(engine.get_tensor_shape("output")),
                                  device="cuda", dtype=torch.float16)
        context.set_tensor_address("input", value.data_ptr())
        context.set_tensor_address("output", destination.data_ptr())
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Engine execution failed")
        torch.cuda.synchronize()
        record.update(execution_finite=bool(destination.isfinite().all()),
                      engine_sha256=sha256(engine_path), input_shape=list(input_shape),
                      weight_shape=list(weights.shape), output_shape=list(destination.shape))
        record["native_weighted_path_observed"] = (
            record["execution_finite"] and
            record["coverage"]["requested_type_weighted_input_count"] > 0)
    except Exception as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
    record["builder_messages"] = logger.messages
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cache = args.output / "cache"
    cache.mkdir(parents=True)
    torch.manual_seed(7331)
    torch.set_num_threads(1)
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    checkpoint = Path("weights") / spec["checkpoint"]
    artifact = check_artifact(checkpoint, spec["checkpoint_sha256"])
    if artifact["status"] != "passed":
        raise ValueError("Pinned PointPillars checkpoint failed verification")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    name, weight = next((name, value) for name, value in state.items()
                       if name.startswith("backbone_2d.blocks.0.") and
                       name.endswith(".weight") and value.ndim == 4)
    if tuple(weight.shape) != (64, 64, 3, 3):
        raise ValueError("Representative pinned convolution shape changed")
    probes = [build_probe(precision, operator, weight.numpy(), cache)
              for operator in ("gemm", "convolution")
              for precision in ("fp16", "fp8", "fp4")]
    controls = all(p["native_weighted_path_observed"] for p in probes
                   if p["requested_precision"] in ("fp16", "fp8"))
    fp4_conv = next(p for p in probes
                   if p["requested_precision"] == "fp4" and p["operator"] == "convolution")
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "backend_precision_feasibility", "pipeline": "pointpillars", "dataset": "kitti",
        "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "tensorrt": trt.__version__, "torch": str(torch.__version__),
        "checkpoint": artifact, "checkpoint_conv_weight": name,
        "controls_passed": controls, "probes": probes,
        "phase_b_ready": False, "study_results": False,
        "latency": "not benchmarked", "energy": "not measured", "accuracy": "not evaluated",
        "sources": [
            "https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/torch_onnx/README.md",
            "https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html",
        ],
        "scope": "Pinned actual Conv2d weights, synthetic cropped feature input; GEMM is a synthetic control. Static block-Q/DQ probe, not a complete NVFP4 double-scale recipe or full model.",
        "finding": "Native FP4 Conv2d unavailable in the selected TensorRT path: FP4 Q/DQ builds and runs, but weighted Conv kernel executes FP16. NVIDIA's supported Conv2d recipes use FP8/INT8.",
        "review_required": controls and fp4_conv["execution_finite"] and not fp4_conv["native_weighted_path_observed"],
        "no_general_absence_claim": "Does not establish impossibility of custom kernels or native GEMM FP4 in other backends.",
    }
    (args.output / "feasibility.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"controls_passed": controls, "review_required": record["review_required"],
                      "weighted_coverage": [{k:p[k] for k in ("requested_precision", "operator", "native_weighted_path_observed")} for p in probes]}, indent=2))
    return 0 if controls else 2


if __name__ == "__main__":
    raise SystemExit(main())
