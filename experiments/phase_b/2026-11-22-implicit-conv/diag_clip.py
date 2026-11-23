"""Descriptive: inside the equalized implicit chain (reference mode, same numerics), per layer, the ratio of the
largest equalized input |x_c / s_c| to its calibrated range (ag * 2688) and the fraction of elements above it
(clipped by the block-scale cap), on 20 validation sweep frames. Ratio > 1 means calibration underestimates ranges.
  python experiments/phase_b/2026-11-22-implicit-conv/diag_clip.py CONFIG"""
import sys
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu, implicit_conv as ic, implicit_equalize as eq

config = sys.argv[1]
spec, entry, root, h, frames = fe.setup(config)
fu.configure_f3("fp4")
ic.install(h.model, equalization=eq.load_factors(f"experiments/phase_b/2026-11-22-implicit-conv/equalization/{config}.json"))
worst = {}
orig = ic.ext_quantize = ic.load().quantize_nchw


class Spy:
    def __getattr__(self, name):
        return getattr(ic.STATE["real"], name)

    def quantize_nchw(self, x, g, inv):
        y = x * inv[None, :, None, None] if inv.numel() else x
        key = (x.shape[1], round(g, 12))
        r = float(y.abs().max()) / (g * 2688.0)
        over = float((y.abs() > g * 2688.0).float().mean())
        a, b = worst.get(key, (0.0, 0.0))
        worst[key] = (max(a, r), max(b, over))
        return ic.STATE["real"].quantize_nchw(x, g, inv)


ic.STATE["real"] = ic.load(); ic.STATE["ext"] = Spy()
for block in h.model.backbone_2d.blocks:  # reference mode quantizes each layer's input with quantize_nchw
    if hasattr(block, "_bmq_chain"):
        block.forward = (lambda b: (lambda x: ic.chain_forward(b, x, True)))(block)
with torch.inference_mode():
    for f in frames[:20]:
        h.run(h.load_frame(f))
for (c, g), (r, o) in worst.items():
    print(f"cin {c:3d} ag {g:.3e}: max |x/s| / range {r:.2f}, max fraction clipped {o:.5f}")
