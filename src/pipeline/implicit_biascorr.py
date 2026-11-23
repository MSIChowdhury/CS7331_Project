"""A5 (STATUS 2026-11-23): empirical bias correction for the implicit FP4 conv chains (Nagel et al., ICCV 2019, Sec. 4.2).

The channels-innermost recipe shrinks activations, and the shrinkage compounds through each ReLU chain. For every
chain conv in forward order, its bias gets the per-output-channel mean difference of the pre-ReLU output, pinned FP4
path minus implicit path, over the FP4 family's frozen calibration frames. The implicit path is evaluated with its
reference (dequantize + F.conv2d, within one BF16 ulp of the kernel) with every earlier correction already applied.
Only biases change, so the kernel and its latency do not.
"""
import json
from pathlib import Path
import torch
from src.pipeline import implicit_conv as ic


def _run(harness, ids, load):
    with torch.inference_mode():
        for frame in ids:
            harness.run(load(frame))
    torch.cuda.synchronize()


def pinned_means(harness, ids, load):
    """{block: {layer: mean pre-ReLU output per channel}} on the pinned path (implicit chains removed)."""
    sums, hooks = {}, []
    for b, block in enumerate(harness.model.backbone_2d.blocks):
        for j, (conv, _, _) in enumerate(ic.chain_spec(block) or []):
            def hook(module, args, out, b=b, j=j):
                acc = sums.setdefault(b, {}).setdefault(j, [torch.zeros(out.shape[1], device=out.device, dtype=torch.float64), 0])
                acc[0] += out.detach().double().sum((0, 2, 3)); acc[1] += out.numel() // out.shape[1]
            hooks.append(conv.register_forward_hook(hook))
    try:
        _run(harness, ids, load)
    finally:
        for h in hooks:
            h.remove()
    return {b: {j: (s / n).float() for j, (s, n) in d.items()} for b, d in sums.items()}


def correct(harness, ids, load, equalization):
    """Corrected biases {block: {layer: tensor}}, layer by layer; leaves the implicit chains installed (reference)."""
    ic.remove(harness.model)
    target = pinned_means(harness, ids, load)
    order = [(b, j) for b in sorted(target) for j in sorted(target[b])]
    biases, shifts = {}, {}
    for b, j in order:
        taps = {}
        ic.install(harness.model, reference=True, equalization=equalization, taps=taps)
        _run(harness, ids, load)
        s, n = taps[b][j]
        layer = harness.model.backbone_2d.blocks[b]._bmq_chain[j]
        delta = target[b][j] - (s / n).float()
        base = layer["bias"] if layer["bias"].numel() else torch.zeros_like(delta)
        layer["bias"] = (base + delta).contiguous()
        biases.setdefault(b, {})[j] = layer["bias"]
        shifts.setdefault(b, {})[j] = float(delta.abs().mean() / target[b][j].abs().mean().clamp_min(1e-12))
        print(f"block {b} layer {j}: mean |shift| / mean |target| = {shifts[b][j]:.4f}", flush=True)
    return biases, shifts


def apply(model, biases):
    for b, d in biases.items():
        for j, bias in d.items():
            model.backbone_2d.blocks[b]._bmq_chain[j]["bias"] = bias.contiguous()


def save(path, biases, shifts, ids):
    Path(path).write_text(json.dumps({"calibration_frames": list(ids), "relative_shift": {str(b): {str(j): v for j, v in d.items()} for b, d in shifts.items()},
        "bias": {str(b): {str(j): v.tolist() for j, v in d.items()} for b, d in biases.items()}}, indent=1) + "\n")


def load_biases(path, device="cuda"):
    d = json.loads(Path(path).read_text())["bias"]
    return {int(b): {int(j): torch.tensor(v, device=device) for j, v in x.items()} for b, x in d.items()}
