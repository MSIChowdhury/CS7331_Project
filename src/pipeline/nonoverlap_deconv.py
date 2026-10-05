"""Existing transposed convolutions lowered to GEMM for kernel == stride.

Only ungrouped, non-overlapping, zero-padding deconvolutions are supported.
This changes the backend implementation, not the detector topology. INT8 is
signed W8A8 with INT32 accumulation and FP32 output; FP16 uses the same
matrix/reshape lowering. Every deployment conversion stays inside forward.
"""
import math
import torch
import torch.nn.functional as F


class NonOverlapDeconv(torch.nn.Module):
    def __init__(self, original, precision, input_scale=None, name="deconv"):
        super().__init__()
        if (original.groups != 1 or original.kernel_size != original.stride
                or original.padding != (0, 0) or original.output_padding != (0, 0)
                or original.dilation != (1, 1)):
            raise ValueError("Requires ungrouped, non-overlapping, zero-padding deconvolution")
        if precision not in ("fp16", "int8"):
            raise ValueError("Only matched FP16/INT8 GEMM implementations supported")
        self.precision, self.layer_name = precision, name
        self.in_channels, self.out_channels = original.in_channels, original.out_channels
        self.kernel_size = original.kernel_size
        self.padded_in = (self.in_channels + 7) // 8 * 8
        self.padded_columns = (self.out_channels * math.prod(self.kernel_size) + 7) // 8 * 8
        matrix = original.weight.detach().float().flatten(1)
        if precision == "int8":
            if input_scale is None or not math.isfinite(input_scale) or input_scale <= 0:
                raise ValueError("Finite positive frozen input scale required")
            self.input_scale = float(input_scale)
            scales = matrix.abs().amax(0).clamp_min(1e-8) / 127
            quantized = (matrix / scales).round().clamp(-127, 127).to(torch.int8)
            self.register_buffer("weight", F.pad(quantized,
                (0, self.padded_columns - matrix.shape[1], 0, self.padded_in - matrix.shape[0])))
            self.register_buffer("weight_scales", scales)
        else:
            self.input_scale = None
            self.register_buffer("weight", F.pad(matrix.half(),
                (0, self.padded_columns - matrix.shape[1], 0, self.padded_in - matrix.shape[0])))
        self.register_buffer("bias", original.bias.detach().float().clone() if original.bias is not None
                             else matrix.new_zeros(self.out_channels))

    def forward(self, value):
        if value.ndim != 4 or value.shape[1] != self.in_channels or not value.is_cuda:
            raise ValueError("Expected CUDA NCHW deconvolution input")
        n, _, h, w = value.shape
        matrix = value.permute(0, 2, 3, 1).reshape(-1, self.in_channels)
        rows = matrix.shape[0]
        padded_rows = max(32, (rows + 7) // 8 * 8)
        if self.precision == "int8":
            matrix = (matrix.float() / self.input_scale).round().clamp(-127, 127).to(torch.int8)
        else:
            matrix = matrix.half()
        matrix = F.pad(matrix, (0, self.padded_in - self.in_channels, 0, padded_rows - rows)).contiguous()
        with torch.cuda.nvtx.range("bmq_second_deconv_" + self.precision + ":" + self.layer_name):
            output = torch._int_mm(matrix, self.weight) if self.precision == "int8" else torch.mm(matrix, self.weight)
        columns = self.out_channels * math.prod(self.kernel_size)
        output = output[:rows, :columns].float()
        if self.precision == "int8":
            output = output * (self.input_scale * self.weight_scales)
        kh, kw = self.kernel_size
        output = output.reshape(n, h, w, self.out_channels, kh, kw)
        output = output.permute(0, 3, 1, 4, 2, 5).reshape(n, self.out_channels, h*kh, w*kw)
        return output + self.bias[None, :, None, None]

    def quantized_reference(self, value):
        """Setup-only reference. Never invoked by forward."""
        if self.precision != "int8":
            raise ValueError("Quantized reference requires INT8")
        weight = self.weight[:self.in_channels, :len(self.weight_scales)].float() * self.weight_scales
        weight = weight.reshape(self.in_channels, self.out_channels, *self.kernel_size)
        features = (value.float()/self.input_scale).round().clamp(-127,127) * self.input_scale
        return F.conv_transpose2d(features, weight, self.bias, stride=self.kernel_size)
