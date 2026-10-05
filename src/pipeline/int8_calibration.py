"""NVIDIA's existing min/max calibrator with a frozen-input audit trail."""
from pathlib import Path
import struct

import numpy as np
import tensorrt as trt
import torch


class MinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, paths, cache_path):
        super().__init__()
        self.paths = iter(paths)
        self.cache_path = Path(cache_path)
        self.tensor = None
        self.batches = 0

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        try:
            path = next(self.paths)
        except StopIteration:
            return None
        array = np.load(path, allow_pickle=False)
        if array.dtype != np.float32 or array.ndim != 4 or array.shape[0] != 1 or not np.isfinite(array).all():
            raise ValueError("Calibration requires finite FP32 batch-one feature tensors")
        self.tensor = torch.from_numpy(array).cuda().contiguous()
        torch.cuda.synchronize()
        self.batches += 1
        return [self.tensor.data_ptr()]

    def read_calibration_cache(self):
        return None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))


def read_calibration_scales(path):
    """Decode TensorRT's text cache; reject invalid or nonpositive scales."""
    lines = Path(path).read_text().splitlines()
    if not lines or not lines[0].startswith("TRT-"):
        raise ValueError("Invalid TensorRT calibration cache")
    scales = {}
    for line in lines[1:]:
        name, encoded = line.rsplit(": ", 1)
        scale = struct.unpack(">f", bytes.fromhex(encoded))[0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid calibration scale")
        scales[name] = scale
    if not scales:
        raise ValueError("Empty calibration cache")
    return scales


def export_explicit_int8(onnx_path, ranges):
    """Existing Q/DQ PTQ: per-tensor absmax activations, per-channel weights.

    Reuse the established FP16 graph/boundary conversion from the FP8 exporter.
    The caller supplies a private copied ONNX graph so prior evidence stays intact.
    """
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    from scripts.check_backbone_precision import export_fp8_qdq

    original = onnx.load(onnx_path)
    weights = {item.name: numpy_helper.to_array(item) for item in original.graph.initializer}
    original_nodes = {node.name: node for node in original.graph.node}
    model = onnx.load(export_fp8_qdq(onnx_path, ranges))
    initializers = {item.name: item for item in model.graph.initializer}
    nodes = {node.name: node for node in model.graph.node}
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        original_node = original_nodes[node.name]
        names = [name for name in ranges if node.name.endswith("/" + name + "/Conv")]
        if len(names) != 1:
            raise ValueError("No unique training activation range for " + node.name)
        weight = weights[original_node.input[1]]
        weight_scale = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1) / 127
        for kind, scale in (("activation", np.array(ranges[names[0]] / 127)),
                            ("weight", weight_scale)):
            prefix = node.name + "_" + kind
            values = np.maximum(scale, np.finfo(np.float16).smallest_subnormal).astype(np.float16)
            initializers[prefix + "_scale"].CopyFrom(numpy_helper.from_array(values, prefix + "_scale"))
            zeros = np.zeros(values.shape, dtype=np.int8)
            initializers[prefix + "_zero"].CopyFrom(numpy_helper.from_array(zeros, prefix + "_zero"))
            for suffix in ("_q", "_dq"):
                quantize = nodes[prefix + suffix]
                del quantize.attribute[:]
                if kind == "weight":
                    quantize.attribute.extend([helper.make_attribute("axis", 0)])
    onnx.checker.check_model(model)
    path = Path(onnx_path).with_name("backbone_int8_explicit.onnx")
    onnx.save(model, path)
    return path
