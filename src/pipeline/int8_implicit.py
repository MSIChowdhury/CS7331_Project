"""Y1 (STATUS 2026-12-02): packed INT8 implicit-GEMM conv chains (native/int8_implicit.cu), the INT8 twin of
implicit_conv. Runs on the matched FP16 family under the fused FP16 glue, exactly where int8_best's TensorRT INT8
chains run, with the same X2b weights and scales: per-tensor activation scale per conv, per-output-channel weight scale
absmax/127. So int8_packed vs int8_best isolates the kernel, and int8_packed vs fp4_implicit isolates the number format
at a fixed kernel design. implicit_conv.remove(model) undoes install().
"""
import os
import types
from pathlib import Path
import torch
from src.pipeline import implicit_conv as ic
from src.pipeline import matrix_lowering as w2

CACHE = Path("experiments/phase_b/2026-12-02-controlled/cache/int8_implicit")
STATE = {"ext": None}


def load(cache=CACHE):
    if STATE["ext"] is not None:
        return STATE["ext"]
    from torch.utils.cpp_extension import load as build
    Path(cache).mkdir(parents=True, exist_ok=True)
    prior = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        STATE["ext"] = build(name="bmq_int8_implicit_sm120",
            sources=[str(w2.NATIVE / "int8_implicit.cpp"), str(w2.NATIVE / "int8_implicit.cu")],
            build_directory=str(cache), extra_cflags=["-O2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"], verbose=False)
    finally:
        if prior is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prior
    return STATE["ext"]


def pack_weight(w):
    """w [cout, cin, 3, 3] FP32 -> (INT8 [cout, 9*cin] in (kh, kw, c) order, FP32 scale [cout]) as the X2b student."""
    ws = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-12) / 127
    q = (w / ws[:, None, None, None]).round().clamp(-127, 127)
    return q.permute(0, 2, 3, 1).reshape(w.shape[0], -1).to(torch.int8).contiguous(), ws.float().contiguous()


def chain_forward(self, x):
    ext = load()
    x = x.float().contiguous()
    n, c, h, w = x.shape
    act, out = ext.quantize_nchw(x, self._bmq_i8[0]["a"]), None
    for i, layer in enumerate(self._bmq_i8):
        last = i == len(self._bmq_i8) - 1
        s, p, cout = layer["stride"], layer["pad"], layer["cout"]
        out, act = ext.conv(act, layer["wq"], layer["ws"], layer["b"], ic.geometry(n, h, w, c, cout, 3, 3, s, s, p, p),
                            layer["a"], True, 0.0 if last else self._bmq_i8[i + 1]["a"], last)
        h, w, c = (h + 2 * p - 3) // s + 1, (w + 2 * p - 3) // s + 1, cout
    return out


def install(model, scales, weights):
    """scales {block: [activation scale per conv]}, weights {block: [(w, b) per conv]} from X2b (int8/<config>-ft.pt).
    Returns the number of blocks swapped."""
    swapped = 0
    for i, block in enumerate(model.backbone_2d.blocks):
        spec = ic.chain_spec(block, "fp16")
        if spec is None:
            continue
        if getattr(block, "_bmq_i8_src", None) is not weights:
            block._bmq_i8, block._bmq_i8_src = [], weights
            for (conv, s, p), a, (w, b) in zip(spec, scales[i], weights[i]):
                wq, ws = pack_weight(w.float().cuda())
                block._bmq_i8.append({"stride": s, "pad": p, "cout": w.shape[0], "a": float(a), "wq": wq, "ws": ws,
                                      "b": b.float().cuda().contiguous()})
        block.forward = types.MethodType(chain_forward, block)
        swapped += 1
    return swapped
