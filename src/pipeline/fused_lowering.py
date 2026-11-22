"""Quantize-on-gather FP4 (2026-11-19, end-to-end fused check; scripts/fused_e2e.py).

On top of the pinned operand-first glue (fast_lowering.py, unchanged), FP4 operators can build their A operand
with native/nvfp4_gather.cu: dense rows, im2col, transposed-conv rows or the sparse gather are packed to NVFP4 in
one pass instead of writing an FP32 operand and packing it separately. The per-block arithmetic is the pinned
packer's, so packed values and scales, and hence detections, are expected bitwise identical (checked by
`scripts.fused_e2e check`). Non-FP4 operators and the unfused path are untouched. use_fused(True/False) swaps the
four lowered forwards at run time; fast_lowering must already be installed.

F3 (2026-11-20): configure(packer="f3", epilogue=True). The F3 packer converts with the hardware e2m1x2 instruction
(gated on an exhaustive self-test against cutlass's software rounding) and stores conv/deconv operands coalesced.
The epilogue replaces `output[:rows, :n].float() + bias` and the following permute/contiguous with one kernel; it
applies to FP16 operators as well as FP4, so the matched FP16* baseline gets the same glue (fair comparison).
fp16_gather=True also gives FP16* a one-pass gather kernel (FP32 input -> padded FP16 operand), the counterpart of
quantize-on-gather, so neither tier keeps PyTorch's generic im2col/pad/cat copies.
"""
import os
from pathlib import Path
import subprocess
import torch
import torch.nn.functional as F
from src.pipeline import fast_lowering as fl
from src.pipeline import matrix_lowering as w2
from src.pipeline.matrix_lowering import LoweredConv2d, LoweredDeconv2d, MatrixOp, ceil_to

CACHE = Path("experiments/phase_b/2026-11-19-fused-e2e/cache/nvfp4_gather")
STATE = {"packer": None, "epilogue": False, "fp16_gather": False}
PACKERS = {"f1": 0, "f2": 1, "f3": 2, "f4": 3}  # f4 (W4b): quantize-once packed gather for sparse convs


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


def raw_fp4(op, x, table, shape, rows):
    """FP4 GEMM on a gathered-and-packed A operand: BF16 [m, padded_n], before the epilogue."""
    m = max(32, ceil_to(rows, 32))
    with torch.cuda.nvtx.range("bmq_lowered_fp4_fused:" + op.name):
        packed, scales = STATE["gather"].gather_pack(x, table, shape, m, op.padded_n, op.padded_k, op.activation_global,
                                                     PACKERS[STATE["packer"]])
        return fl.EXTENSION["fp4"].gemm(packed, scales, op.packed_weight, op.weight_scales, m, op.padded_n,
                                        op.padded_k, op.activation_global * op.weight_global)


def gathered_fp16(op, x, table, shape, rows):
    """FP16 operand by one gather kernel (fp16_gather) or None to build it with fast_lowering's code."""
    if not STATE["fp16_gather"]:
        return None
    return STATE["gather"].gather_half(x, table, shape, max(32, ceil_to(rows, 32)), op.padded_k)


def raw_fp16(op, matrix):
    """The FP16 tier's GEMM exactly as fast_lowering.gemm calls it, before the epilogue."""
    with torch.cuda.nvtx.range("bmq_lowered_" + op.precision + ":" + op.name):
        return torch.mm(matrix, op.typed)


def finish(op, raw, rows, mode=0, nb=0, h=0, w=0, kh=1, kw=1, bias2=None):
    """GEMM output -> FP32 in the next module's layout; fused kernel or fast_lowering's glue, same values."""
    if STATE["epilogue"]:
        empty = raw.new_empty(0, dtype=torch.float32)
        return STATE["gather"].epilogue(raw, empty if op.bias is None else op.bias, empty if bias2 is None else bias2,
                                        mode, rows, op.n, nb, h, w, kh, kw)
    output = raw[:rows, :op.n].float()
    output = output if op.bias is None else output + op.bias
    if mode == 1:
        return output.reshape(nb, h, w, op.n).permute(0, 3, 1, 2).contiguous()
    if mode == 2:
        output = output.reshape(nb, h, w, op.n // (kh * kw), kh, kw).permute(0, 3, 1, 4, 2, 5)
        output = output.reshape(nb, op.n // (kh * kw), h * kh, w * kw)
        return output if bias2 is None else output + bias2[None, :, None, None]
    return output


def fused_gemm(op, x, table, shape, rows):
    """F1/F2 path, unchanged: FP4 GEMM plus fast_lowering's epilogue, FP32 [rows, n]."""
    return finish(op, raw_fp4(op, x, table, shape, rows), rows)


def kind(op):
    """'fp4' for a packed FP4 operator, 'fp16' for an FP16 operator under the fused epilogue, else None."""
    if not fl.deployed(op):
        return None
    if op.precision == "fp4" and STATE["packer"]:
        return "fp4"
    if op.precision == "fp16" and (STATE["epilogue"] or STATE["fp16_gather"]):
        return "fp16"
    return None


def matrix_forward(self, x):
    k = kind(self)
    if k is None or x.ndim != 2 or x.shape[1] != self.k:
        return fl.matrix_forward(self, x)
    rows = x.shape[0]
    if k == "fp4":
        x = x.float().contiguous()
        return finish(self, raw_fp4(self, x, x, geometry(0, rows, self.k), rows), rows)
    xf = x.float().contiguous()
    matrix = gathered_fp16(self, xf, xf, geometry(0, rows, self.k), rows)
    if matrix is None:
        matrix, view = fl.buffer(self, rows, x.device)
        view.copy_(x)
    return finish(self, raw_fp16(self, matrix), rows)


def conv_forward(self, x):
    op = self.op
    k = kind(op)
    if k is None:
        return fl.conv_forward(self, x)
    n, c, h, w = x.shape
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = self.kernel_size, self.stride, self.padding, self.dilation
    hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if c * kh * kw != op.k:
        raise ValueError("Convolution operand shape mismatch at " + op.name)
    rows = n * hout * wout
    if k == "fp4":
        x = x.float().contiguous()
        raw = raw_fp4(op, x, x, geometry(1, rows, op.k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, hout, wout), rows)
    elif STATE["fp16_gather"]:
        x = x.float().contiguous()
        raw = raw_fp16(op, gathered_fp16(op, x, x, geometry(1, rows, op.k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw,
                                                             hout, wout), rows))
    else:  # fast_lowering.conv_forward's operand build, verbatim
        q = F.pad(fl.storage(fl.quantize(op, x)), (pw, pw, ph, ph))
        s = q.stride()
        windows = q.as_strided((n, hout, wout, c, kh, kw), (s[0], s[2] * sh, s[3] * sw, s[1], s[2] * dh, s[3] * dw))
        matrix, view = fl.buffer(op, rows, x.device)
        view.view(n, hout, wout, c, kh, kw).copy_(windows)
        raw = raw_fp16(op, matrix)
    if op.n != self.out_channels:
        raise ValueError("Convolution output channel mismatch at " + op.name)
    return finish(op, raw, rows, 1, n, hout, wout)


def deconv_forward(self, x):
    op = self.op
    k = kind(op)
    if k is None:
        return fl.deconv_forward(self, x)
    n, c, h, w = x.shape
    kh, kw = self.kernel_size
    rows = n * h * w
    if k == "fp4":
        x = x.float().contiguous()
        raw = raw_fp4(op, x, x, geometry(2, rows, op.k, n, c, h, w), rows)
    elif STATE["fp16_gather"]:
        x = x.float().contiguous()
        raw = raw_fp16(op, gathered_fp16(op, x, x, geometry(2, rows, op.k, n, c, h, w), rows))
    else:
        matrix, view = fl.buffer(op, rows, x.device)
        view.view(n, h, w, c).copy_(fl.storage(fl.quantize(op, x)).permute(0, 2, 3, 1))
        raw = raw_fp16(op, matrix)
    if op.n != self.out_channels * kh * kw:
        raise ValueError("Deconvolution output shape mismatch at " + op.name)
    return finish(op, raw, rows, 2, n, h, w, kh, kw, self.bias)


def sparse_forward(self, source):
    op = self.op
    k = kind(op)
    if k is None:
        return fl.sparse_forward(self, source)
    if source.features.ndim != 2 or source.features.shape[1] != self.in_channels:
        raise ValueError("Sparse input channel mismatch")
    indices, shape, table = self.neighbours(source)
    rows = len(table)
    if k == "fp4":
        features = source.features.float().contiguous()
        raw = raw_fp4(op, features, table.contiguous(), geometry(
            3, rows, op.k, n=len(features), c=self.in_channels, volume=self.volume), rows)
    elif STATE["fp16_gather"]:
        features = source.features.float().contiguous()
        raw = raw_fp16(op, gathered_fp16(op, features, table.contiguous(), geometry(
            3, rows, op.k, n=len(features), c=self.in_channels, volume=self.volume), rows))
    else:  # fast_lowering.sparse_forward's operand build, verbatim
        q = fl.storage(fl.quantize(op, source.features))
        q = torch.cat([q, q.new_zeros((1, self.in_channels))])
        matrix, view = fl.buffer(op, rows, q.device)
        if op.padded_k == op.k:
            torch.index_select(q, 0, table.reshape(-1), out=view.view(rows * self.volume, self.in_channels))
        else:
            view.copy_(q[table].reshape(rows, -1))
        raw = raw_fp16(op, matrix)
    output = source.replace_feature(finish(op, raw, rows))
    output.indices, output.spatial_shape = indices, shape
    return output


# The F3 glue as timed in experiments/phase_b/2026-11-20-fused-e2e-f3 (fused_e2e --f3), by the cell's precision:
# FP4 cells -> F3 packer + epilogue; FP16 cells (matched FP16*) -> one-pass FP16 gather + epilogue.
F3_GLUE = {"fp4": ("f3", True, False), "fp16": (None, True, True)}
F4_GLUE = {"fp4": ("f4", True, False), "fp16": (None, True, True)}  # W4b: byte-identical to F3 operands


def configure_f3(precision):
    """Install the F3 glue for a cell of this backbone precision; returns the (packer, epilogue, fp16_gather) used."""
    if precision not in F3_GLUE:
        raise ValueError("F3 glue is defined for FP4 and FP16 cells only, not " + precision)
    configure(*F3_GLUE[precision])
    return F3_GLUE[precision]


def configure(packer=None, epilogue=False, fp16_gather=False):
    """packer: None (pinned unfused FP4), "f1", "f2" or "f3"; epilogue: fused GEMM epilogue for FP16 and FP4;
    fp16_gather: one-pass FP16 operand gather (FP16* counterpart of quantize-on-gather)."""
    from src.pipeline.sparse_lowering import LoweredSparseConv
    if not fl.ORIGINAL:  # fl.installed() turns False once our forwards replace its own
        raise RuntimeError("fast_lowering must be installed first")
    if packer not in (None, *PACKERS):
        raise ValueError(packer)
    if (packer or epilogue or fp16_gather) and "gather" not in STATE:
        STATE["gather"] = load_gather_fp4()
    if packer in ("f3", "f4") and "cvt_checked" not in STATE:
        mismatches, first = STATE["gather"].selftest_cvt()
        if mismatches:
            raise RuntimeError(f"hardware e2m1 conversion differs from cutlass on {mismatches} inputs (first {first:#x})")
        STATE["cvt_checked"] = True
    STATE.update(packer=packer, epilogue=bool(epilogue), fp16_gather=bool(fp16_gather))
    on = bool(packer or epilogue or fp16_gather)
    pick = (matrix_forward, conv_forward, deconv_forward, sparse_forward) if on else (
        fl.matrix_forward, fl.conv_forward, fl.deconv_forward, fl.sparse_forward)
    MatrixOp.forward, LoweredConv2d.forward, LoweredDeconv2d.forward, LoweredSparseConv.forward = pick


def use_fused(on, fast=False):
    """F1/F2 interface: quantize-on-gather with F1's kernel, or F2's (fast=True); fast_lowering's epilogue."""
    configure(("f2" if fast else "f1") if on else None)
