"""Training-only feature comparisons and FP32 substitution controls.

These helpers do not change a deployed backend or select a precision tier.
Reference values, including pre-ReLU BatchNorm outputs, are preserved.
"""
import math
import torch


def feature_metrics(value, reference):
    if value.shape != reference.shape or value.numel() == 0:
        raise ValueError("Nonempty matching feature shapes required")
    value, reference = value.float(), reference.float()
    if not torch.isfinite(value).all() or not torch.isfinite(reference).all():
        raise ValueError("Finite features required")
    actual_norm, reference_norm = float(value.norm()), float(reference.norm())
    delta = float((value - reference).norm())
    cosine = float((value * reference).sum()) / (actual_norm * reference_norm) if actual_norm and reference_norm else None
    return {
        "relative_l2": delta / reference_norm if reference_norm else (0.0 if not actual_norm else None),
        "cosine": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
        "norm_ratio": actual_norm / reference_norm if reference_norm else None,
        "zero_fraction": float((value == 0).float().mean()),
        "reference_zero_fraction": float((reference == 0).float().mean()),
        "shape": list(value.shape), "finite": True,
    }


def quantization_metrics(value, scale):
    if not math.isfinite(scale) or scale <= 0 or not torch.isfinite(value).all() or value.numel() == 0:
        raise ValueError("Finite inputs and a positive finite scale required")
    rounded = (value.float() / scale).round()
    nonzero = value != 0
    count = int(nonzero.sum())
    return {"scale": scale, "absmax": float(value.abs().max()),
            "clipped_fraction": float((rounded.abs() > 127).float().mean()),
            "rounded_to_zero_fraction": float((rounded == 0).float().mean()),
            "nonzero_rounded_to_zero_fraction": float(((rounded == 0) & nonzero).sum()) / count if count else None,
            "original_zero_fraction": float((~nonzero).float().mean())}


def reference_trace(backbone, value):
    inputs, blocks, branches, raw, bn = [], [], [], [], []
    for block, branch in zip(backbone.blocks, backbone.deblocks):
        inputs.append(value)
        value = block(value)
        blocks.append(value)
        weighted = branch[0](value)
        normalized = branch[1](weighted)
        raw.append(weighted.clone())
        bn.append(normalized.clone())
        branches.append(branch[2](normalized))
    return {"inputs": inputs, "blocks": blocks, "branches": branches,
            "raw": raw, "bn": bn, "output": torch.cat(branches, dim=1)}


def candidate_branch(backbone, index, value):
    if index == 0 and backbone.downsample is not None:
        return backbone.downsample(value)
    return backbone.deblocks[str(index)](value)


def candidate_trace(backbone, value, reference=None, replace_blocks=(), replace_branches=()):
    """Fixed debugging substitutions; never installed in production."""
    if (replace_blocks or replace_branches) and reference is None:
        raise ValueError("Substitutions require an original FP32 backbone")
    if any(i not in range(3) for i in (*replace_blocks, *replace_branches)):
        raise ValueError("Substitution index outside three-block topology")
    blocks, branches = [], []
    for i, engine in enumerate(backbone.engines):
        value = reference.blocks[i](value) if i in replace_blocks else engine(value)
        blocks.append(value)
        branches.append(reference.deblocks[i](value) if i in replace_branches else candidate_branch(backbone, i, value))
    return {"blocks": blocks, "branches": branches, "output": torch.cat(branches, dim=1)}


CONTROLS = {
    **{"fp32_block_" + str(i): ((i,), ()) for i in range(3)},
    **{"fp32_branch_" + str(i): ((), (i,)) for i in range(3)},
    "fp32_all_blocks": ((0, 1, 2), ()),
    "fp32_all_branches": ((), (0, 1, 2)),
    "fp32_all": ((0, 1, 2), (0, 1, 2)),
}
