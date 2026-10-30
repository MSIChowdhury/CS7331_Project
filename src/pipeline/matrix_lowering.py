"""Shared native GEMM lowering for per-family matched tiers (2026-10-29 plan, W2).

Every tier in a family uses one geometry: K padded to 32, N to 16 and M to 32.
Weights are converted/packed once; activation casts, scaling, padding, packing
and output slicing stay inside forward so future timing includes them.
Precision semantics follow PRECISION_CONTRACT.md:
  fp16/bf16  typed operands, cuBLAS FP32 matrix accumulation
  fp8        E4M3 operands, frozen per-tensor scales, FP32 accumulation
  int8       signed symmetric W8A8, per-output-channel weights, per-tensor
             activations, INT32 accumulation
  fp4        NVFP4: E2M1 values, 16-element E4M3 block scales and a frozen
             FP32 global scale per operand (CUTLASS SM120 block-scaled GEMM)
"""
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from src.data.kitti_manifest import sha256

LOWERED_PRECISIONS = ("fp16", "bf16", "fp8", "int8", "fp4")
CALIBRATED_PRECISIONS = ("fp8", "int8", "fp4")
CUTLASS_COMMIT = "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"
NATIVE = Path(__file__).parent / "native"
FP8_MAX, INT8_MAX, E2M1_MAX, E4M3_MAX = 448.0, 127.0, 6.0, 448.0


def ceil_to(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def load_packed_fp4(cache):
    from torch.utils.cpp_extension import load
    import subprocess
    if subprocess.check_output(["git", "-C", "/opt/cutlass", "rev-parse", "HEAD"], text=True).strip() != CUTLASS_COMMIT:
        raise ValueError("CUTLASS source revision changed")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    prior = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        return load(name="bmq_nvfp4_packed_sm120",
            sources=[str(NATIVE / "nvfp4_packed.cpp"), str(NATIVE / "nvfp4_packed.cu")],
            build_directory=str(cache), extra_include_paths=[
                "/opt/cutlass/include", "/opt/cutlass/tools/util/include", "/opt/cutlass/examples/common",
                "/opt/cutlass/examples/79_blackwell_geforce_gemm"],
            extra_cflags=["-O2"], extra_cuda_cflags=["-O2", "--expt-relaxed-constexpr",
                "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"], verbose=False)
    finally:
        if prior is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prior


def source_identity():
    return {str(p): sha256(p) for p in (Path(__file__), NATIVE / "nvfp4_packed.cpp", NATIVE / "nvfp4_packed.cu")}


class MatrixOp(torch.nn.Module):
    """y = x @ weight.T + bias in one native tier; FP32 in and out."""
    def __init__(self, weight, bias, precision, name, extension=None):
        super().__init__()
        if precision not in LOWERED_PRECISIONS:
            raise ValueError("Unknown lowered precision")
        if precision == "fp4" and extension is None:
            raise ValueError("FP4 requires the pinned packed NVFP4 extension")
        if weight.ndim != 2 or not weight.is_cuda:
            raise ValueError("CUDA rank-two weight required")
        self.precision, self.name, self.extension = precision, name, extension
        self.n, self.k = weight.shape
        self.padded_k, self.padded_n = ceil_to(self.k, 32), ceil_to(self.n, 16)
        padded = F.pad(weight.detach().float(), (0, self.padded_k - self.k, 0, self.padded_n - self.n))
        self.register_buffer("weight", padded.contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().float().clone())
        self.calibrating, self.frozen = False, False
        self.observed_amax = 0.0
        if precision not in CALIBRATED_PRECISIONS:
            self.freeze()

    def observe(self, x):
        self.observed_amax = max(self.observed_amax, float(x.detach().abs().max()))

    def freeze(self, activation_amax=None):
        if self.frozen:
            raise ValueError("Operator already frozen: " + self.name)
        w = self.weight
        if self.precision in CALIBRATED_PRECISIONS:
            amax = self.observed_amax if activation_amax is None else float(activation_amax)
            if not math.isfinite(amax) or amax <= 0:
                raise ValueError("Finite positive training activation range required: " + self.name)
            self.activation_amax = amax
        if self.precision == "fp16":
            self.typed = w.half().t()
        elif self.precision == "bf16":
            self.typed = w.bfloat16().t()
        elif self.precision == "fp8":
            self.activation_scale = torch.tensor(amax / FP8_MAX, device=w.device)
            self.weight_scale = (w.abs().max() / FP8_MAX).clamp_min(1e-12)
            # Contiguous [N,K] viewed as column-major [K,N] for cuBLASLt.
            self.typed = (w / self.weight_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).t()
        elif self.precision == "int8":
            self.activation_scale = amax / INT8_MAX
            self.weight_scale = (w.abs().amax(1) / INT8_MAX).clamp_min(1e-12)
            self.typed = torch.round(w / self.weight_scale[:, None]).clamp(-INT8_MAX, INT8_MAX).to(torch.int8).t()
            self.output_scale = (self.weight_scale * self.activation_scale).contiguous()
        else:
            self.activation_global = amax / (E2M1_MAX * E4M3_MAX)
            self.weight_global = max(float(w.abs().max()) / (E2M1_MAX * E4M3_MAX), 1e-12)
            # Operand-B scale layout depends on n and k only; packed once.
            self.packed_weight, self.weight_scales, _ = self.extension.pack(
                w, 128, self.padded_n, False, self.weight_global, False)
        self.frozen = True

    def padded(self, x):
        rows = x.shape[0]
        m = max(32, ceil_to(rows, 32))
        return F.pad(x.float(), (0, self.padded_k - self.k, 0, m - rows)).contiguous(), rows

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.k:
            raise ValueError("Matrix operand shape mismatch at " + self.name)
        if self.calibrating:
            self.observe(x)
            output = x.float() @ self.weight[:self.n, :self.k].t()
            return output if self.bias is None else output + self.bias
        if not self.frozen:
            raise ValueError("Uncalibrated operator cannot execute: " + self.name)
        matrix, rows = self.padded(x)
        with torch.cuda.nvtx.range("bmq_lowered_" + self.precision + ":" + self.name):
            if self.precision == "fp16":
                output = torch.mm(matrix.half(), self.typed)
            elif self.precision == "bf16":
                output = torch.mm(matrix.bfloat16(), self.typed)
            elif self.precision == "fp8":
                packed = (matrix / self.activation_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                output = torch._scaled_mm(packed, self.typed, scale_a=self.activation_scale,
                    scale_b=self.weight_scale, out_dtype=torch.bfloat16, use_fast_accum=False)
            elif self.precision == "int8":
                packed = torch.round(matrix / self.activation_scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
                output = torch._int_mm(packed, self.typed).float() * self.output_scale
            else:
                packed, scales, _ = self.extension.pack(matrix, matrix.shape[0], self.padded_n, True,
                                                        self.activation_global, False)
                output = self.extension.gemm(packed, scales, self.packed_weight, self.weight_scales,
                    matrix.shape[0], self.padded_n, self.padded_k, self.activation_global * self.weight_global)
        output = output[:rows, :self.n].float()
        return output if self.bias is None else output + self.bias

    def quantized_reference(self, x):
        """Setup-only FP32 product of the restored quantized operands; never used by forward."""
        matrix, rows = self.padded(x)
        w = self.weight
        if self.precision in ("fp16", "bf16"):
            dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
            a, b = matrix.to(dtype).float(), w.to(dtype).float()
        elif self.precision == "fp8":
            a = (matrix / self.activation_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * self.activation_scale
            b = self.typed.t().float() * self.weight_scale
        elif self.precision == "int8":
            a = torch.round(matrix / self.activation_scale).clamp(-INT8_MAX, INT8_MAX) * self.activation_scale
            b = self.typed.t().float() * self.weight_scale[:, None]
        else:
            _, _, a = self.extension.pack(matrix, matrix.shape[0], self.padded_n, True, self.activation_global, True)
            _, _, b = self.extension.pack(w, matrix.shape[0], self.padded_n, False, self.weight_global, True)
        output = (a @ b.t())[:rows, :self.n]
        return output if self.bias is None else output + self.bias

    def describe(self):
        record = {"name": self.name, "precision": self.precision, "n": self.n, "k": self.k,
                  "padded_n": self.padded_n, "padded_k": self.padded_k, "row_multiple": 32}
        if self.precision in CALIBRATED_PRECISIONS:
            record["activation_amax"] = self.activation_amax
        return record


def fold_batchnorm(weight, bias, bn):
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    shift = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    folded = weight.detach().float() * scale.reshape(-1, *([1] * (weight.ndim - 1)))
    return folded, shift if bias is None else shift + bias.detach().float() * scale


class LoweredConv2d(torch.nn.Module):
    """Dense im2col convolution; optional inference BatchNorm folded into the weights."""
    def __init__(self, conv, bn, precision, name, extension=None):
        super().__init__()
        if conv.groups != 1 or conv.padding_mode != "zeros" or isinstance(conv.padding, str):
            raise ValueError("Only ungrouped zero-padded convolutions are lowered")
        weight, bias = conv.weight, conv.bias
        if bn is not None:
            weight, bias = fold_batchnorm(weight, bias, bn)
        self.out_channels = weight.shape[0]
        self.kernel_size, self.stride = conv.kernel_size, conv.stride
        self.padding, self.dilation = conv.padding, conv.dilation
        self.op = MatrixOp(weight.flatten(1), bias, precision, name, extension)

    def forward(self, x):
        n, _, h, w = x.shape
        columns = F.unfold(x.float(), self.kernel_size, self.dilation, self.padding, self.stride)
        hout = (h + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
        wout = (w + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
        output = self.op(columns.transpose(1, 2).reshape(n * hout * wout, -1))
        return output.reshape(n, hout, wout, self.out_channels).permute(0, 3, 1, 2).contiguous()


class LoweredDeconv2d(torch.nn.Module):
    """Non-overlapping transposed convolution (kernel == stride) as one GEMM."""
    def __init__(self, deconv, precision, name, extension=None):
        super().__init__()
        if (deconv.kernel_size != deconv.stride or deconv.padding != (0, 0)
                or deconv.output_padding != (0, 0) or deconv.groups != 1 or deconv.dilation != (1, 1)):
            raise ValueError("Only non-overlapping transposed convolutions are lowered")
        self.out_channels, self.kernel_size = deconv.out_channels, deconv.kernel_size
        self.register_buffer("bias", None if deconv.bias is None else deconv.bias.detach().float().clone())
        self.op = MatrixOp(deconv.weight.detach().float().flatten(1).t(), None, precision, name, extension)

    def forward(self, x):
        n, c, h, w = x.shape
        kh, kw = self.kernel_size
        output = self.op(x.float().permute(0, 2, 3, 1).reshape(-1, c))
        output = output.reshape(n, h, w, self.out_channels, kh, kw).permute(0, 3, 1, 4, 2, 5)
        output = output.reshape(n, self.out_channels, h * kh, w * kw)
        return output if self.bias is None else output + self.bias[None, :, None, None]


class LoweredLinear(torch.nn.Module):
    def __init__(self, linear, precision, name, extension=None):
        super().__init__()
        self.out_features = linear.out_features
        self.op = MatrixOp(linear.weight, linear.bias, precision, name, extension)

    def forward(self, x):
        shape = x.shape
        return self.op(x.reshape(-1, shape[-1])).reshape(*shape[:-1], self.out_features)


def lowered_ops(module):
    return [m for m in module.modules() if isinstance(m, MatrixOp)]


def set_calibrating(module, enabled):
    for op in lowered_ops(module):
        if op.precision in CALIBRATED_PRECISIONS and not op.frozen:
            op.calibrating = enabled


def freeze_all(module):
    for op in lowered_ops(module):
        if not op.frozen:
            op.calibrating = False
            op.freeze()
