"""A4 (STATUS 2026-11-22): per-input-channel equalization for the implicit FP4 conv chains.

Channels-innermost NVFP4 blocks put 16 channels of one pixel under one scale, so an outlier channel underflows the
others. Following data-free/cross-layer equalization (Nagel et al., ICCV 2019) and SmoothQuant (Xiao et al., ICML 2023),
each conv input channel c is quantized as x_c / s_c and its weights as w_c * s_c, s_c = sqrt(act_amax_c / w_amax_c):
the product, and so the conv, is unchanged. act_amax_c comes only from the FP4 family's own frozen training-split
calibration frames (the frames its activation_global was calibrated on), observed on the pinned FP4 path.
"""
import json
from pathlib import Path
import torch
from src.pipeline import implicit_conv as ic

E2M1_E4M3 = 6.0 * 448.0


def observe(harness, ids, load):
    """{block: {layer: per-channel amax of that conv's FP32 input}} over the calibration frames (pinned FP4 path)."""
    stats, hooks = {}, []
    for b, block in enumerate(harness.model.backbone_2d.blocks):
        spec = ic.chain_spec(block)
        for j, (conv, _, _) in enumerate(spec or []):
            def hook(module, args, b=b, j=j):
                amax = args[0].detach().float().abs().amax((0, 2, 3))
                d = stats.setdefault(b, {})
                d[j] = amax if j not in d else torch.maximum(d[j], amax)
            hooks.append(conv.register_forward_pre_hook(hook))
    try:
        with torch.inference_mode():
            for frame in ids:
                harness.run(load(frame))
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    return stats


def factors(harness, stats):
    """{block: {layer: s}} with s_c = sqrt(act_amax_c / w_amax_c); s_c = 1 where either range is zero."""
    out = {}
    for b, block in enumerate(harness.model.backbone_2d.blocks):
        spec = ic.chain_spec(block)
        for j, (conv, _, _) in enumerate(spec or []):
            op = conv.op
            w = op.weight[:op.n, :op.k].reshape(op.n, op.k // 9, 9)
            w_amax, a_amax = w.abs().amax((0, 2)), stats[b][j]
            s = torch.where((w_amax > 0) & (a_amax > 0), torch.sqrt(a_amax / w_amax.clamp_min(1e-30)), torch.ones_like(a_amax))
            out.setdefault(b, {})[j] = s
    return out


def save(path, stats, s, ids):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"calibration_frames": list(ids),
        "act_amax": {str(b): {str(j): v.tolist() for j, v in d.items()} for b, d in stats.items()},
        "s": {str(b): {str(j): v.tolist() for j, v in d.items()} for b, d in s.items()}}, indent=1) + "\n")


def load_factors(path, device="cuda"):
    d = json.loads(Path(path).read_text())
    return ({int(b): {int(j): torch.tensor(v, device=device) for j, v in x.items()} for b, x in d["act_amax"].items()},
            {int(b): {int(j): torch.tensor(v, device=device) for j, v in x.items()} for b, x in d["s"].items()})
