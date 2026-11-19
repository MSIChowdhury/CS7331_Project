"""Quantize-on-gather FP4 (2026-11-19, end-to-end fused check; scripts/fused_e2e.py).

On top of the pinned operand-first glue (fast_lowering.py, unchanged), FP4 operators can build their A operand
with native/nvfp4_gather.cu: dense rows, im2col, transposed-conv rows or the sparse gather are packed to NVFP4 in
one pass instead of writing an FP32 operand and packing it separately. The per-block arithmetic is the pinned
packer's, so packed values and scales, and hence detections, are expected bitwise identical (checked by
`scripts.fused_e2e check`). Non-FP4 operators and the unfused path are untouched. use_fused(True/False) swaps the
four lowered forwards at run time; fast_lowering must already be installed.
"""
import os
from pathlib import Path
import subprocess
import torch
from src.pipeline import fast_lowering as fl
from src.pipeline import matrix_lowering as w2
from src.pipeline.matrix_lowering import LoweredConv2d, LoweredDeconv2d, MatrixOp, ceil_to

CACHE = Path("experiments/phase_b/2026-11-19-fused-e2e/cache/nvfp4_gather")
STATE = {}


def load_gather_fp4(cache=CACHE):
    """The quantize-on-gather packer; same CUTLASS revision and flags as fast_lowering.load_cached_fp4."""
    from torch.utils.cpp_extension import load
    if subprocess.check_output(["git", "-C", "/opt/cutlass", "rev-parse", "HEAD"], text=True).strip() != w2.CUTLASS_COMMIT:
        raise ValueError("CUTLASS source revision changed")
    Path(cache).mkdir(parents=True, exist_ok=True)
    prior = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        return load(name="bmq_nvfp4_gather_sm120",
            sources=[str(w2.NATIVE / "nvfp4_gather.cpp"), str(w2.NATIVE / "nvfp4_gather.cu")],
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


def geometry(mode, rows, k, n=0, c=0, h=0, w=0, kh=0, kw=0, sh=0, sw=0, ph=0, pw=0, dh=0, dw=0, hout=0, wout=0,
             volume=0):
    """The 18 fields of GatherParams in nvfp4_gather.cu, in order."""
    return [mode, rows, k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, hout, wout, volume]


def fused_gemm(op, x, table, shape, rows):
    """FP4 GEMM on a gathered-and-packed A operand; same GEMM call and epilogue as fast_lowering.gemm."""
    m = max(32, ceil_to(rows, 32))
    with torch.cuda.nvtx.range("bmq_lowered_fp4_fused:" + op.name):
        packed, scales = STATE["gather"].gather_pack(x, table, shape, m, op.padded_n, op.padded_k, op.activation_global,
                                                     STATE.get("fast", False))
        output = fl.EXTENSION["fp4"].gemm(packed, scales, op.packed_weight, op.weight_scales, m, op.padded_n,
                                          op.padded_k, op.activation_global * op.weight_global)
    output = output[:rows, :op.n].float()
    return output if op.bias is None else output + op.bias


def active(op):
    return op.precision == "fp4" and fl.deployed(op)


def matrix_forward(self, x):
    if not active(self) or x.ndim != 2 or x.shape[1] != self.k:
        return fl.matrix_forward(self, x)
    x = x.float().contiguous()
    return fused_gemm(self, x, x, geometry(0, x.shape[0], self.k), x.shape[0])


def conv_forward(self, x):
    op = self.op
    if not active(op):
        return fl.conv_forward(self, x)
    n, c, h, w = x.shape
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = self.kernel_size, self.stride, self.padding, self.dilation
    hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if c * kh * kw != op.k:
        raise ValueError("Convolution operand shape mismatch at " + op.name)
    x = x.float().contiguous()
    rows = n * hout * wout
    output = fused_gemm(op, x, x, geometry(1, rows, op.k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, hout, wout), rows)
    return output.reshape(n, hout, wout, self.out_channels).permute(0, 3, 1, 2).contiguous()


def deconv_forward(self, x):
    op = self.op
    if not active(op):
        return fl.deconv_forward(self, x)
    n, c, h, w = x.shape
    kh, kw = self.kernel_size
    x = x.float().contiguous()
    output = fused_gemm(op, x, x, geometry(2, n * h * w, op.k, n, c, h, w), n * h * w)
    output = output.reshape(n, h, w, self.out_channels, kh, kw).permute(0, 3, 1, 4, 2, 5)
    output = output.reshape(n, self.out_channels, h * kh, w * kw)
    return output if self.bias is None else output + self.bias[None, :, None, None]


def sparse_forward(self, source):
    op = self.op
    if not active(op):
        return fl.sparse_forward(self, source)
    if source.features.ndim != 2 or source.features.shape[1] != self.in_channels:
        raise ValueError("Sparse input channel mismatch")
    indices, shape, table = self.neighbours(source)
    features = source.features.float().contiguous()
    rows = len(table)
    output = source.replace_feature(fused_gemm(op, features, table.contiguous(), geometry(
        3, rows, op.k, n=len(features), c=self.in_channels, volume=self.volume), rows))
    output.indices, output.spatial_shape = indices, shape
    return output


def use_fused(on, fast=False):
    """Swap the lowered forwards between the pinned glue and quantize-on-gather for FP4 operators.
    fast=True selects the F2 packer (one 8-byte store per block, coalesced reads); F1's kernel otherwise."""
    from src.pipeline.sparse_lowering import LoweredSparseConv
    if not fl.ORIGINAL:  # fl.installed() turns False once our forwards replace its own
        raise RuntimeError("fast_lowering must be installed first")
    if on and "gather" not in STATE:
        STATE["gather"] = load_gather_fp4()
    STATE["fast"] = bool(on and fast)
    pick = (matrix_forward, conv_forward, deconv_forward, sparse_forward) if on else (
        fl.matrix_forward, fl.conv_forward, fl.deconv_forward, fl.sparse_forward)
    MatrixOp.forward, LoweredConv2d.forward, LoweredDeconv2d.forward, LoweredSparseConv.forward = pick
