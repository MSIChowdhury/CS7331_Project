"""Channel-padded upstream spconv INT8, with a separate setup-only auditor.

Zero channels preserve convolution semantics; they satisfy spconv 2.3.8's
C/K multiples-of-32 restriction. Packing, padding, slicing, quantization and
dequantization stay inside the production call. Normalization stays FP32.
"""
import copy
import math
import torch
import torch.nn.functional as F
from spconv.core import ConvAlgo
from spconv.pytorch.modules import SparseModule
from spconv.pytorch.quantization.quantized.conv import SparseConv
from src.pipeline.sparse_int8 import aligned_features


class PaddedSparseInt8(SparseModule):
    def __init__(self, original, input_scale, output_scale, name):
        super().__init__()
        if original.groups != 1 or original.transposed or original.inverse:
            raise ValueError("Only forward, ungrouped SECOND sparse convolutions supported")
        if not all(math.isfinite(s) and s > 0 for s in (input_scale, output_scale)):
            raise ValueError("Finite positive frozen scales required")
        self.input_scale, self.output_scale = float(input_scale), float(output_scale)
        self.layer_name = name
        self.in_channels, self.out_channels = original.in_channels, original.out_channels
        self.padded_in = (self.in_channels + 31) // 32 * 32
        self.padded_out = (self.out_channels + 31) // 32 * 32
        weight = original.weight.detach().float()
        if weight.shape[0] != self.out_channels or weight.shape[-1] != self.in_channels:
            raise ValueError("Expected upstream KRSC weight layout")
        shape = (self.padded_out, *weight.shape[1:-1], self.padded_in)
        padded = weight.new_zeros(shape)
        padded[:self.out_channels, ..., :self.in_channels] = weight
        scales = padded.flatten(1).abs().amax(1).clamp_min(1e-8) / 127
        quantized = torch.quantize_per_channel(
            padded, scales, torch.zeros_like(scales, dtype=torch.long), 0, torch.qint8)
        self.native = SparseConv(original.ndim, self.padded_in, self.padded_out,
            original.kernel_size, stride=original.stride, padding=original.padding,
            dilation=original.dilation, groups=1, bias=True, subm=original.subm,
            output_padding=original.output_padding, transposed=False, inverse=False,
            indice_key=original.indice_key, algo=ConvAlgo.MaskImplicitGemm,
            device=weight.device).eval()
        bias = weight.new_zeros(self.padded_out)
        if original.bias is not None:
            bias[:self.out_channels] = original.bias.detach().float()
        self.native.set_weight_bias(quantized, bias)
        self.native.scale, self.native.zero_point = self.output_scale, 0

    def forward(self, source):
        # Shape/dtype checks are metadata only: no reductions or host CUDA sync.
        if source.features.ndim != 2 or source.features.shape[1] != self.in_channels:
            raise ValueError("Sparse input channel mismatch")
        features = source.features.float()
        if self.padded_in != self.in_channels:
            features = F.pad(features, (0, self.padded_in - self.in_channels))
        quantized = torch.quantize_per_tensor(features, self.input_scale, 0, torch.qint8)
        with torch.cuda.nvtx.range("bmq_second_padded_int8:" + self.layer_name):
            output = self.native(source.replace_feature(quantized))
        values = output.features.dequantize()
        if self.padded_out != self.out_channels:
            values = values[:, :self.out_channels].contiguous()
        return output.replace_feature(values)

    def coverage(self):
        return {"input_channels": self.in_channels, "output_channels": self.out_channels,
                "native_input_channels": self.padded_in, "native_output_channels": self.padded_out,
                "weighted_input_dtype": "torch.qint8", "weighted_weight_dtype": str(self.native.weight().dtype),
                "native_output_dtype": "torch.qint8", "boundary_dtype": "torch.float32",
                "production_costs": ["input cast", "zero padding", "quantization",
                                    "native sparse convolution", "dequantization", "output slice/contiguous"]}


class SparseInt8ReferenceAudit(SparseModule):
    """Setup wrapper only. Remove this entire wrapper before measuring."""
    def __init__(self, adapter, original):
        super().__init__()
        self.adapter = adapter
        self.reference = copy.deepcopy(original).float().eval()
        with torch.no_grad():
            weight = adapter.native.weight().dequantize()
            self.reference.weight.copy_(weight[:adapter.out_channels, ..., :adapter.in_channels])
        self.checks = []

    def forward(self, source):
        # Snapshot before either operator can mutate the shared indice cache.
        reference_input = source.replace_feature(torch.quantize_per_tensor(
            source.features.float(), self.adapter.input_scale, 0, torch.qint8).dequantize())
        reference_input.indice_dict = dict(source.indice_dict)
        output = self.adapter(source)
        reference = self.reference(reference_input)
        reference_values = aligned_features(reference.indices, reference.features, output.indices,
                                            output.spatial_shape, output.batch_size)
        expected = torch.quantize_per_tensor(
            reference_values, self.adapter.output_scale, 0, torch.qint8).dequantize()
        if not bool(output.features.isfinite().all()):
            raise ValueError("Nonfinite native output")
        steps = float((output.features - expected).abs().max()) / self.adapter.output_scale
        if steps > 2.01:
            raise ValueError("Sparse INT8 differs by more than two quantization steps")
        self.checks.append({**self.adapter.coverage(), "input_rows": len(source.features),
            "output_rows": len(output.features), "coordinates_matched": True,
            "max_quantization_steps_vs_reference": steps,
            "input_clipped_values": int((source.features.abs() > 127 * self.adapter.input_scale).sum()),
            "output_clipped_values": int((reference_values.abs() > 127 * self.adapter.output_scale).sum())})
        return output
