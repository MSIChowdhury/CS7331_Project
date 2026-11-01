"""Operand-first glue for the lowered GEMM families (W6, approved 2026-10-31: time-boxed optimization).

The W2 glue (matrix_lowering.py, sparse_lowering.py; pinned) builds every GEMM operand in FP32: dense
convolutions run F.unfold in FP32, then transpose, pad and cast copies; sparse convolutions gather FP32
rows; FP8/INT8 quantize the expanded matrix. Measured overhead dominated the lowered forward.

Here the same operand is built once in its tier dtype: per-tensor quantization (FP8/INT8) and casts
(FP16/BF16) are elementwise with zero mapping to zero, so they commute with im2col, sparse gathering and
zero padding; they run first, on the unexpanded tensor, and the expanded operand is written once into the
padded buffer. FP4 keeps an FP32 operand; its activations are packed by the same CUDA kernels compiled with
nvfp4_packed_cached.cpp, which makes the SM120 device check once instead of on every call (~0.7 ms host
time each); frozen weights stay packed by the pinned extension. GEMM calls,
frozen weights, scales, NVTX ranges and output epilogues are unchanged in arithmetic, so outputs are
expected bitwise identical to the W2 glue; scripts/check_fast_lowering.py verifies that per operator.
Installed at run time; records produced on it are stamped and the dispatcher requires the stamp.
"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from src.data.kitti_manifest import sha256
from src.pipeline import matrix_lowering as w2
from src.pipeline.matrix_lowering import FP8_MAX, INT8_MAX, LoweredConv2d, LoweredDeconv2d, MatrixOp, ceil_to

GLUE = ("operand-first: tier-dtype cast/quantize before im2col/gather, one padded-operand write; "
        "FP4 activation packing with a once-per-device SM120 check (fast_lowering v1)")
SOURCES = ("src/pipeline/fast_lowering.py", "scripts/run_fast_lowering.py",
           "src/pipeline/native/nvfp4_packed_cached.cpp", "src/pipeline/native/nvfp4_packed.cu")
EXTENSION_CACHE = Path("experiments/phase_a_setup/2026-10-31-fast-lowering/cache/nvfp4_cached")
OPERAND = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn, "int8": torch.int8,
           "fp4": torch.float32}
ORIGINAL = {}
EXTENSION = {}


def load_cached_fp4(cache=EXTENSION_CACHE):
    """The pinned packer/GEMM kernels with a once-per-device check; same flags as load_packed_fp4."""
    from torch.utils.cpp_extension import load
    import os
    import subprocess
    if subprocess.check_output(["git", "-C", "/opt/cutlass", "rev-parse", "HEAD"], text=True).strip() != w2.CUTLASS_COMMIT:
        raise ValueError("CUTLASS source revision changed")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    prior = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        return load(name="bmq_nvfp4_packed_sm120_cached",
            sources=[str(w2.NATIVE / "nvfp4_packed_cached.cpp"), str(w2.NATIVE / "nvfp4_packed.cu")],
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


def storage(t):
    """FP8 has no copy/pad/index kernels everywhere; move its bytes as uint8 (0x00 is +0.0)."""
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def quantize(op, x):
    """Elementwise operand conversion, arithmetic identical to MatrixOp.forward."""
    if op.precision == "fp16":
        return x.half()
    if op.precision == "bf16":
        return x.bfloat16()
    if op.precision == "fp8":
        return (x.float() / op.activation_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if op.precision == "int8":
        return torch.round(x.float() / op.activation_scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return x.float()


def buffer(op, rows, device):
    """Padded [M, K] operand buffer with zeroed padding; returns (buffer, writable [rows, k] view)."""
    m = max(32, ceil_to(rows, 32))
    out = torch.empty((m, op.padded_k), dtype=OPERAND[op.precision], device=device)
    raw = storage(out)
    if op.padded_k > op.k:
        raw[:rows, op.k:].zero_()
    if m > rows:
        raw[rows:].zero_()
    return out, raw[:rows, :op.k]


def gemm(op, matrix, rows):
    """Tier GEMM on a padded operand plus the W2 epilogue; FP32 output [rows, n]."""
    with torch.cuda.nvtx.range("bmq_lowered_" + op.precision + ":" + op.name):
        if op.precision in ("fp16", "bf16"):
            output = torch.mm(matrix, op.typed)
        elif op.precision == "fp8":
            output = torch._scaled_mm(matrix, op.typed, scale_a=op.activation_scale, scale_b=op.weight_scale,
                                      out_dtype=torch.bfloat16, use_fast_accum=False)
        elif op.precision == "int8":
            output = torch._int_mm(matrix, op.typed).float() * op.output_scale
        else:
            extension = EXTENSION["fp4"]
            packed, scales, _ = extension.pack(matrix, matrix.shape[0], op.padded_n, True,
                                               op.activation_global, False)
            output = extension.gemm(packed, scales, op.packed_weight, op.weight_scales,
                                       matrix.shape[0], op.padded_n, op.padded_k,
                                       op.activation_global * op.weight_global)
    output = output[:rows, :op.n].float()
    return output if op.bias is None else output + op.bias


def deployed(op):
    return op.frozen and not op.calibrating


def matrix_forward(self, x):
    if not deployed(self) or x.ndim != 2 or x.shape[1] != self.k:
        return ORIGINAL["matrix"](self, x)
    rows = x.shape[0]
    matrix, view = buffer(self, rows, x.device)
    view.copy_(storage(quantize(self, x)) if self.precision in ("fp8", "int8") else x)
    return gemm(self, matrix, rows)


def conv_forward(self, x):
    op = self.op
    if not deployed(op):
        return ORIGINAL["conv"](self, x)
    n, c, h, w = x.shape
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = self.kernel_size, self.stride, self.padding, self.dilation
    hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if c * kh * kw != op.k:
        raise ValueError("Convolution operand shape mismatch at " + op.name)
    q = F.pad(storage(quantize(op, x)), (pw, pw, ph, ph))
    s = q.stride()
    windows = q.as_strided((n, hout, wout, c, kh, kw), (s[0], s[2] * sh, s[3] * sw, s[1], s[2] * dh, s[3] * dw))
    rows = n * hout * wout
    matrix, view = buffer(op, rows, x.device)
    view.view(n, hout, wout, c, kh, kw).copy_(windows)
    output = gemm(op, matrix, rows)
    return output.reshape(n, hout, wout, self.out_channels).permute(0, 3, 1, 2).contiguous()


def deconv_forward(self, x):
    op = self.op
    if not deployed(op):
        return ORIGINAL["deconv"](self, x)
    n, c, h, w = x.shape
    kh, kw = self.kernel_size
    rows = n * h * w
    matrix, view = buffer(op, rows, x.device)
    view.view(n, h, w, c).copy_(storage(quantize(op, x)).permute(0, 2, 3, 1))
    output = gemm(op, matrix, rows)
    output = output.reshape(n, h, w, self.out_channels, kh, kw).permute(0, 3, 1, 4, 2, 5)
    output = output.reshape(n, self.out_channels, h * kh, w * kw)
    return output if self.bias is None else output + self.bias[None, :, None, None]


def sparse_forward(self, source):
    op = self.op
    if not deployed(op):
        return ORIGINAL["sparse"](self, source)
    if source.features.ndim != 2 or source.features.shape[1] != self.in_channels:
        raise ValueError("Sparse input channel mismatch")
    indices, shape, table = self.neighbours(source)
    q = storage(quantize(op, source.features))
    q = torch.cat([q, q.new_zeros((1, self.in_channels))])
    rows = len(table)
    matrix, view = buffer(op, rows, q.device)
    if op.padded_k == op.k:
        torch.index_select(q, 0, table.reshape(-1), out=view.view(rows * self.volume, self.in_channels))
    else:
        view.copy_(q[table].reshape(rows, -1))
    output = source.replace_feature(gemm(op, matrix, rows))
    output.indices, output.spatial_shape = indices, shape
    return output


def install():
    from src.pipeline.sparse_lowering import LoweredSparseConv
    if ORIGINAL:
        return
    if not EXTENSION:
        EXTENSION["fp4"] = load_cached_fp4()
    ORIGINAL.update(matrix=MatrixOp.forward, conv=LoweredConv2d.forward, deconv=LoweredDeconv2d.forward,
                    sparse=LoweredSparseConv.forward)
    MatrixOp.forward, LoweredConv2d.forward, LoweredDeconv2d.forward = matrix_forward, conv_forward, deconv_forward
    LoweredSparseConv.forward = sparse_forward


def uninstall():
    from src.pipeline.sparse_lowering import LoweredSparseConv
    if not ORIGINAL:
        return
    MatrixOp.forward, LoweredConv2d.forward = ORIGINAL["matrix"], ORIGINAL["conv"]
    LoweredDeconv2d.forward, LoweredSparseConv.forward = ORIGINAL["deconv"], ORIGINAL["sparse"]
    ORIGINAL.clear()


def installed():
    return bool(ORIGINAL) and w2.MatrixOp.forward is matrix_forward


def stamp(path):
    """Mark a record produced with the operand-first glue installed."""
    if not installed():
        raise RuntimeError("Operand-first lowering glue is not installed")
    path = Path(path)
    record = json.loads(path.read_text())
    record["lowering_glue"] = GLUE
    record.setdefault("implementation_sha256", {}).update({name: sha256(Path(name)) for name in SOURCES})
    path.write_text(json.dumps(record, indent=2) + "\n")


def lowered_family_evidence(evidence):
    """Registered lowered family of a cell, or None; lowered families must be on the reviewed glue."""
    from src.pipeline.lowered_backends import FACTORY
    from src.pipeline.study_backends import verify_record
    identity = evidence.get("family")
    if identity is None:
        return None
    family, _ = verify_record(identity["path"], identity["sha256"])
    if family.get("factory") != FACTORY:
        return None
    glue = family.get("evidence", {}).get("glue")
    if family.get("lowering_glue") != GLUE or glue is None:
        raise ValueError("Lowered family was not registered on the operand-first glue")
    record, _ = verify_record(glue["path"], glue["sha256"])
    if record.get("lowering_glue") != GLUE or record.get("setup_sha256") != family["evidence"]["setup"]["sha256"]:
        raise ValueError("Lowered family glue evidence does not cover its setup")
    return family


def study_harness_from_spec(spec, precision, root, evidence):
    """Top-level active dispatcher: lowered cells run on the operand-first glue; others unchanged."""
    from src.pipeline.fixed_order_dsvt import study_harness_from_spec as delegate
    lowered = lowered_family_evidence(evidence) is not None
    if lowered:
        install()
    harness = delegate(spec, precision, root, evidence)
    if lowered:
        harness.wrapper.report["lowering_glue"] = GLUE
    return harness
