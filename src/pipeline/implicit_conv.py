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


def pack_weight(op, cin, kh, kw, s=None, global_scale=None):
    """The op's folded FP32 weight [cout, cin*kh*kw] in (c, kh, kw) order -> packed rows in (kh, kw, c) order;
    s: optional per-input-channel equalization factors (weights multiplied by s_c)."""
    w = op.weight[:op.n, :op.k].reshape(op.n, cin, kh, kw).permute(0, 2, 3, 1)
    if s is not None:
        w = w * s
    w = w.reshape(op.n, -1).contiguous()
    return load().quantize_rows(w, op.weight_global if global_scale is None else global_scale)


def geometry(n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh=1, dw=1):
    return [n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh, dw]


def chain_spec(block, precision="fp4"):
    """[(LoweredConv2d, stride, pad)] if block is ZeroPad2d + (LoweredConv2d of this precision, Identity, ReLU)*,
    else None. The matched FP16 family has the same blocks (precision "fp16"); trt_chain uses them for X1/X2."""
    from src.pipeline.matrix_lowering import LoweredConv2d
    mods = list(block)
    if not mods or not isinstance(mods[0], torch.nn.ZeroPad2d) or len(set(mods[0].padding)) != 1 or (len(mods) - 1) % 3:
        return None
    convs, extra = [], mods[0].padding[0]
    for i in range(1, len(mods), 3):
        conv, bn, act = mods[i:i + 3]
        if not (isinstance(conv, LoweredConv2d) and isinstance(bn, torch.nn.Identity) and isinstance(act, torch.nn.ReLU)):
            return None
        op = conv.op
        if (op.precision != precision or conv.kernel_size != (3, 3) or conv.dilation != (1, 1) or conv.stride[0] != conv.stride[1]
                or conv.padding[0] != conv.padding[1] or (op.k // 9) % 64 or op.n % 64):
            return None
        convs.append((conv, conv.stride[0], conv.padding[0] + extra))
        extra = 0
    return convs


def chain_forward(self, x, reference=False, compare=None, taps=None, roundtrip=False):
    """The block's output (FP32 NCHW) from one quantize pass and one implicit conv per layer.
    reference=True computes the same recipe with dequantized operands and F.conv2d (test oracle).
    roundtrip=True (ablation, 2026-11-24): each conv writes FP32 only and a separate pass packs it for the next conv."""
    ext = load()
    x = x.float().contiguous()
    n, c, h, w = x.shape
    bits, scales = ext.quantize_nchw(x, self._bmq_chain[0]["ag"], self._bmq_chain[0]["inv_s"])
    out = None
    for i, layer in enumerate(self._bmq_chain):
        last = i == len(self._bmq_chain) - 1
        nxt = 0.0 if last else self._bmq_chain[i + 1]["ag"]
        nxt_inv = layer["inv_s"].new_empty(0) if last else self._bmq_chain[i + 1]["inv_s"]
        s, p, cout = layer["stride"], layer["pad"], layer["cout"]
        if reference:
            xa = dequantize(bits, scales, layer["ag"]).reshape(n, h, w, c).permute(0, 3, 1, 2)
            wa = dequantize(*layer["w"], layer["wg"]).reshape(cout, 3, 3, c).permute(0, 3, 1, 2)
            y = torch.nn.functional.conv2d(xa, wa, stride=s, padding=p).bfloat16().float()
            if taps is not None:  # A5: pre-ReLU per-channel sum and count
                pre = y if layer["bias"].numel() == 0 else y + layer["bias"][None, :, None, None]
                acc = taps.setdefault(i, [torch.zeros(cout, device=y.device, dtype=torch.float64), 0])
                acc[0] += pre.double().sum((0, 2, 3)); acc[1] += pre.numel() // cout
            y = torch.relu(y if layer["bias"].numel() == 0 else y + layer["bias"][None, :, None, None])
            out = y.contiguous()
            if not last:
                bits, scales = ext.quantize_nchw(out, nxt, nxt_inv)
        elif roundtrip and not last:  # ablation: FP32 round trip between convs, packing in a separate pass
            out = ext.conv(bits, scales, *layer["w"], layer["bias"], geometry(n, h, w, c, cout, 3, 3, s, s, p, p),
                           layer["ag"] * layer["wg"], True, 0.0, True, nxt_inv)[0]
            bits, scales = ext.quantize_nchw(out, nxt, nxt_inv)
        else:
            inputs = (bits, scales)
            out, bits, scales = ext.conv(bits, scales, *layer["w"], layer["bias"],
                                         geometry(n, h, w, c, cout, 3, 3, s, s, p, p), layer["ag"] * layer["wg"],
                                         True, nxt, last or compare is not None, nxt_inv)
            if compare is not None:  # this layer alone, from the same packed input (teacher forcing)
                xa = dequantize(*inputs, layer["ag"]).reshape(n, h, w, c).permute(0, 3, 1, 2)
                wa = dequantize(*layer["w"], layer["wg"]).reshape(cout, 3, 3, c).permute(0, 3, 1, 2)
                y = torch.nn.functional.conv2d(xa, wa, stride=s, padding=p).bfloat16().float()
                ref = torch.relu(y if layer["bias"].numel() == 0 else y + layer["bias"][None, :, None, None])
                ulp = (ref.abs() * 2 ** -7).clamp_min(1e-6)
                same = True if last else bool(torch.equal(ext.quantize_nchw(out.contiguous(), nxt, nxt_inv)[0], bits))
                compare.append({"layer": i, "fraction_beyond_one_bf16_ulp": float(((out - ref).abs() > ulp).float().mean()),
                                "max_abs_diff": float((out - ref).abs().max()), "packed_equals_requantized": same})
        h, w, c = (h + 2 * p - 3) // s + 1, (w + 2 * p - 3) // s + 1, cout
    return out


def install(model, reference=False, compare=None, equalization=None, blocks=None, taps=None, roundtrip=False):
    """Swap every eligible backbone_2d block to the implicit chain; returns the number of blocks swapped.
    compare: a list that receives per-layer teacher-forced checks against the reference (test only).
    equalization: (act_amax, s) from implicit_equalize ({block: {layer: tensor}}), or None.
    taps: {block: {}} receiving pre-ReLU channel sums per layer (reference mode only; A5 bias correction)."""
    import types
    swapped = 0
    for b, block in enumerate(model.backbone_2d.blocks):
        spec = chain_spec(block)
        if spec is None or (blocks is not None and b not in blocks):  # blocks: diagnostic subset
            continue
        key = equalization is not None
        if getattr(block, "_bmq_key", None) != key:
            block._bmq_chain, block._bmq_key = [], key
            for j, (conv, s, p) in enumerate(spec):
                op = conv.op
                empty = torch.empty(0, device=op.weight.device)
                layer = {"stride": s, "pad": p, "cout": op.n, "bias": op.bias if op.bias is not None else empty}
                if equalization is None:
                    layer.update(ag=float(op.activation_global), wg=float(op.weight_global), inv_s=empty,
                                 w=pack_weight(op, op.k // 9, 3, 3))
                else:
                    amax, factor = equalization[0][b][j], equalization[1][b][j]
                    w = op.weight[:op.n, :op.k].reshape(op.n, op.k // 9, 3, 3) * factor[None, :, None, None]
                    wg = max(float(w.abs().max()) / 2688.0, 1e-12)  # E2M1_MAX * E4M3_MAX, as MatrixOp.freeze
                    layer.update(ag=float((amax / factor).max()) / 2688.0, wg=wg, inv_s=(1.0 / factor).contiguous(),
                                 w=pack_weight(op, op.k // 9, 3, 3, factor, wg))
                block._bmq_chain.append(layer)
        t = None if taps is None else taps.setdefault(b, {})
        block.forward = types.MethodType(lambda self, x, r=reference, c=compare, t=t, rt=roundtrip: chain_forward(self, x, r, c, t, rt),
                                         block)
        swapped += 1
    return swapped


def remove(model):
    for block in getattr(model.backbone_2d, "blocks", ()):  # production harnesses wrap backbone_2d
        block.__dict__.pop("forward", None)
