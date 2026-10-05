"""Adapt existing eligible spconv kernels; no new sparse-convolution math."""
import copy
import torch
from spconv.core import ConvAlgo
from spconv.pytorch.modules import SparseModule
from spconv.pytorch.quantization.quantized.conv import SparseConv


def aligned_features(source_indices, source_values, target_indices, spatial_shape, batch_size):
    """Match sparse rows by coordinates; row order is not part of the semantics."""
    if source_indices.shape != target_indices.shape or source_indices.shape[1] != len(spatial_shape) + 1:
        raise ValueError("Sparse coordinate shape mismatch")
    def keys(indices):
        values = torch.zeros(len(indices), dtype=torch.int64, device=indices.device)
        for axis, bound in enumerate([batch_size, *spatial_shape]):
            coordinates = indices[:, axis].long()
            if not bool(((coordinates >= 0) & (coordinates < bound)).all()):
                raise ValueError("Sparse coordinate outside spatial bounds")
            values = values * bound + coordinates
        return values
    source_keys, target_keys = keys(source_indices), keys(target_indices)
    source_sorted, source_order = source_keys.sort()
    target_sorted, target_order = target_keys.sort()
    if not torch.equal(source_sorted, target_sorted) or (len(source_sorted) > 1 and bool((source_sorted[1:] == source_sorted[:-1]).any())):
        raise ValueError("Native/reference sparse coordinate sets disagree")
    inverse = torch.empty_like(target_order)
    inverse[target_order] = torch.arange(len(target_order), device=target_order.device)
    return source_values[source_order[inverse]]


class AuditedSparseInt8(SparseModule):
    """Quantize/execute/dequantize at an explicit FP32 boundary.

    Quantization, conversions and optional numerical audit are inside forward.
    This setup adapter is not a production timing path while audit is enabled.
    """
    def __init__(self, original, input_scale, output_scale, name, audit=True):
        super().__init__()
        if original.in_channels % 32 or original.out_channels % 32:
            raise ValueError("Upstream sparse INT8 requires channel multiples of 32")
        if not (input_scale > 0 and output_scale > 0):
            raise ValueError("Positive frozen training scales required")
        self.input_scale, self.output_scale = float(input_scale), float(output_scale)
        self.layer_name, self.audit = name, audit
        self.checks = []
        weight = original.weight.detach().float()
        scales = weight.flatten(1).abs().amax(1).clamp_min(1e-8) / 127
        quantized = torch.quantize_per_channel(weight, scales, torch.zeros_like(scales, dtype=torch.long), 0, torch.qint8)
        self.native = SparseConv(original.ndim, original.in_channels, original.out_channels,
            original.kernel_size, stride=original.stride, padding=original.padding,
            dilation=original.dilation, groups=original.groups, bias=True,
            subm=original.subm, output_padding=original.output_padding,
            transposed=original.transposed, inverse=original.inverse,
            indice_key=original.indice_key, algo=ConvAlgo.MaskImplicitGemm, device="cuda").eval()
        bias = original.bias.detach().float() if original.bias is not None else torch.zeros(original.out_channels, device="cuda")
        self.native.set_weight_bias(quantized, bias)
        self.native.scale, self.native.zero_point = self.output_scale, 0
        self.reference = copy.deepcopy(original).float().eval() if audit else None
        if self.reference is not None:
            with torch.no_grad():
                self.reference.weight.copy_(quantized.dequantize())

    def forward(self, source):
        quantized = torch.quantize_per_tensor(source.features.float(), self.input_scale, 0, torch.qint8)
        with torch.cuda.nvtx.range("bmq_second_sparse_int8:" + self.layer_name):
            output = self.native(source.replace_feature(quantized))
        values = output.features.dequantize()
        if output.features.dtype != torch.qint8 or not output.features.is_cuda or not values.isfinite().all():
            raise ValueError("Invalid native sparse INT8 output")
        if self.audit:
            reference_input = source.replace_feature(quantized.dequantize())
            reference_input.indice_dict = dict(source.indice_dict)
            reference = self.reference(reference_input)
            reference_values = aligned_features(reference.indices, reference.features, output.indices,
                                                output.spatial_shape, output.batch_size)
            expected = torch.quantize_per_tensor(reference_values, self.output_scale, 0, torch.qint8).dequantize()
            steps = float((values - expected).abs().max()) / self.output_scale
            if steps > 2.01:
                raise ValueError("Sparse INT8 differs by more than two quantization steps")
            self.checks.append({"input_rows": len(source.features), "output_rows": len(values),
                "cuda": True, "weighted_input_dtype": str(quantized.dtype),
                "weighted_weight_dtype": str(self.native.weight().dtype),
                "output_dtype": str(output.features.dtype), "max_quantization_steps_vs_reference": steps,
                "input_clipped_values": int((source.features.abs() > 127 * self.input_scale).sum()),
                "output_clipped_values": int((reference_values.abs() > 127 * self.output_scale).sum())})
        return output.replace_feature(values)
