"""Same TensorRT backend for both pilot tiers; inspect actual INT8 execution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch


class BackboneExport(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, spatial_features):
        return self.backbone({"spatial_features": spatial_features})["spatial_features_2d"]


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.tensor = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        try:
            path = next(self.paths)
        except StopIteration:
            return None
        self.tensor = torch.from_numpy(np.load(path)).cuda().contiguous()
        torch.cuda.synchronize()
        return [self.tensor.data_ptr()]

    def read_calibration_cache(self):
        return None  # Never reuse calibration from different frames/weights.

    def write_calibration_cache(self, cache):
        pass


def build_engines(pipeline, calibration_raw, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with torch.inference_mode():
        for raw in calibration_raw:
            batch = pipeline.pfn(pipeline.pillarize(raw))
            sample = batch["spatial_features"].float().contiguous()
            path = output / f"calibration_{raw['frame_id']}.npy"
            np.save(path, sample.cpu().numpy())
            paths.append(path)
        onnx_path = output / "backbone.onnx"
        torch.onnx.export(BackboneExport(pipeline.model.backbone_2d).eval(), sample,
                          str(onnx_path), input_names=["spatial_features"],
                          output_names=["spatial_features_2d"], opset_version=17,
                          dynamo=False)
    logger = trt.Logger(trt.Logger.WARNING)
    # FP32 is an export-correctness check on calibration input, not a pilot
    # sweep condition. Comparing different precisions cannot validate export.
    for precision in ("fp32_check", "fp16", "int8"):
        print(f"Building TensorRT {precision} backbone", flush=True)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_path.read_bytes()):
            raise RuntimeError("\n".join(str(parser.get_error(i))
                                         for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if precision != "fp32_check":
            config.set_flag(trt.BuilderFlag.FP16)
        config.clear_flag(trt.BuilderFlag.TF32)
        if precision == "int8":
            config.set_flag(trt.BuilderFlag.INT8)
            calibrator = EntropyCalibrator(paths)
            config.int8_calibrator = calibrator
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT {precision} build failed; no fallback allowed")
        engine_path = output / f"backbone_{precision}.engine"
        engine_path.write_bytes(bytes(serialized))
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        inspector = engine.create_engine_inspector()
        details = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        (output / f"layers_{precision}.json").write_text(details)
        layers = json.loads(details).get("Layers", [])
        int8_layers = [layer for layer in layers
                       if "convolution" in str(layer.get("LayerType", "")).lower()
                       and any("int8" in str(tensor).lower()
                               for tensor in layer.get("Inputs", []))]
        if precision == "int8" and not int8_layers:
            raise RuntimeError("Engine inspector found no INT8 convolution input. "
                               "Refusing to report a floating-point fallback as INT8.")


class TensorRTBackbone:
    def __init__(self, path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize {path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input_name = "spatial_features"
        self.output_name = "spatial_features_2d"
        if any(self.engine.get_tensor_dtype(name) != trt.float32
               for name in (self.input_name, self.output_name)):
            raise RuntimeError("Pilot requires FP32 engine boundary tensors in both tiers")
        shape = tuple(self.engine.get_tensor_shape(self.output_name))
        if min(shape) < 1:
            raise RuntimeError("Pilot requires fixed batch-one tensor shapes")
        self.output = torch.empty(shape, device="cuda", dtype=torch.float32)

    def __call__(self, value):
        value = value.float().contiguous()
        if tuple(value.shape) != tuple(self.engine.get_tensor_shape(self.input_name)):
            raise ValueError("TensorRT backbone input shape mismatch")
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        value.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            self.context.set_tensor_address(self.input_name, value.data_ptr())
            self.context.set_tensor_address(self.output_name, self.output.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            # Cached outputs must not alias the reusable engine output buffer.
            result = self.output.clone()
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        return result
