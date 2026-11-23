"""A (STATUS 2026-11-22): NVFP4 implicit-GEMM convolution chains (native/nvfp4_implicit.cu).

Dense 3x3 conv chains (a backbone block: ZeroPad2d, then Conv + folded BN + ReLU repeated) run on packed NVFP4 NHWC
activations: the block input is quantized once, every convolution loads packed blocks with im2col addressing, and
its epilogue (alpha, BF16 rounding, bias, ReLU) quantizes the output for the next convolution. Only the block output
is written as FP32 NCHW (for the deblock and the next block). K order is (kh, kw, c), so this is a different FP4
recipe from the pinned (c, kh, kw) one: weights are re-quantized from the folded FP32 weights, and accuracy must be
re-measured. use_implicit(model, on) swaps the forward of every eligible BaseBEVBackbone block.
"""
import os
from pathlib import Path
import subprocess
import torch
from src.pipeline import matrix_lowering as w2

CACHE = Path("experiments/phase_b/2026-11-22-implicit-conv/cache/nvfp4_implicit")
STATE = {"ext": None}
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def load(cache=CACHE):
    if STATE["ext"] is not None:
        return STATE["ext"]
    from torch.utils.cpp_extension import load as build
    if subprocess.check_output(["git", "-C", "/opt/cutlass", "rev-parse", "HEAD"], text=True).strip() != w2.CUTLASS_COMMIT:
        raise ValueError("CUTLASS source revision changed")
    Path(cache).mkdir(parents=True, exist_ok=True)
    prior = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        STATE["ext"] = build(name="bmq_nvfp4_implicit_sm120",
            sources=[str(w2.NATIVE / "nvfp4_implicit.cpp"), str(w2.NATIVE / "nvfp4_implicit.cu")],
            build_directory=str(cache), extra_include_paths=["/opt/cutlass/include"], extra_cflags=["-O2"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_120a,code=sm_120a",
                               "-lineinfo"], verbose=False)
    finally:
        if prior is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prior
    return STATE["ext"]


def dequantize(bits, scales, global_scale):
    """Packed rows -> FP32 [rows, 2 * bits.shape[1]], value * (scale * global) exactly as the pinned packer's reference."""
    lut = E2M1.to(bits.device)
    values = torch.stack((lut[(bits & 15).long()], lut[(bits >> 4).long()]), -1).flatten(1)
    scale = scales.view(torch.float8_e4m3fn).float() * global_scale
    return values * scale.repeat_interleave(16, 1)


def pack_weight(op, cin, kh, kw):
    """The op's folded FP32 weight [cout, cin*kh*kw] in (c, kh, kw) order -> packed rows in (kh, kw, c) order."""
    w = op.weight[:op.n, :op.k].reshape(op.n, cin, kh, kw).permute(0, 2, 3, 1).reshape(op.n, -1).contiguous()
    return load().quantize_rows(w, op.weight_global)


def geometry(n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh=1, dw=1):
    return [n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh, dw]
