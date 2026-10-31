"""Lowered matched families for the remaining native cells (2026-10-29 plan, W3-W5).

Each family lowers every weighted backbone operator of one configuration with
the shared GEMM geometry and carries its own FP16 baseline (decision D1).
Policies, identical across a family's tiers:
  - VFE, dense head and NMS stay on the original FP32 checkpoint path.
  - Dense 2D block convolutions fold inference BatchNorm (as the TensorRT
    families do); deblock and sparse/position-embedding BatchNorm stay FP32.
  - DSVT LayerNorm stays FP32; the unweighted attention core (QK^T, softmax,
    AV) runs in FP16 scaled-dot-product attention for every tier.
  - Calibrated tiers freeze per-operator activation ranges from the 100
    frozen training identities with the FP32 upstream path; held-out frames
    never select scales.
"""
from pathlib import Path
import torch
import torch.nn.functional as F
from src.pipeline.matrix_lowering import (LoweredConv2d, LoweredDeconv2d, LoweredLinear, MatrixOp,
                                          lowered_ops)

FAMILY_TIERS = {
    "pointpillars_kitti": ("fp16", "fp4"),
    "pointpillars_nuscenes": ("fp16", "fp4"),
    "second_kitti": ("fp16", "bf16", "fp8", "fp4"),
    "dsvt_kitti": ("fp16", "fp8", "int8", "fp4"),
}
# Lowered GEMMs. DSVT: 8 attention blocks x (Q, K, V, output) + 16 FFN + 16
# position-embedding linears + 12 dense convolutions + 2 deconvolutions.
WEIGHTED_OPERATORS = {"pointpillars_kitti": 19, "pointpillars_nuscenes": 19,
                      "second_kitti": 26, "dsvt_kitti": 78}
ATTENTION_DTYPE = torch.float16


class LoweredMultiheadAttention(torch.nn.Module):
    """nn.MultiheadAttention(batch_first) with native Q/K/V/output projections."""
    def __init__(self, mha, precision, name, extension=None):
        super().__init__()
        if (not mha.batch_first or not mha._qkv_same_embed_dim or mha.in_proj_bias is None
                or mha.bias_k is not None or mha.add_zero_attn):
            raise ValueError("Only batch-first packed-projection attention is lowered")
        e = mha.embed_dim
        w, b = mha.in_proj_weight, mha.in_proj_bias
        self.heads, self.embed_dim = mha.num_heads, e
        self.q = MatrixOp(w[:e], b[:e], precision, name + ".in_proj_q", extension)
        self.k = MatrixOp(w[e:2 * e], b[e:2 * e], precision, name + ".in_proj_k", extension)
        self.v = MatrixOp(w[2 * e:], b[2 * e:], precision, name + ".in_proj_v", extension)
        self.out = MatrixOp(mha.out_proj.weight, mha.out_proj.bias, precision, name + ".out_proj", extension)

    def split(self, op, x):
        b, s, _ = x.shape
        return op(x.reshape(-1, self.embed_dim)).reshape(b, s, self.heads, -1).transpose(1, 2).to(ATTENTION_DTYPE)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None):
        if attn_mask is not None:
            raise ValueError("DSVT passes only key padding masks")
        b, s, _ = query.shape
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        output = F.scaled_dot_product_attention(self.split(self.q, query), self.split(self.k, key),
                                                self.split(self.v, value), attn_mask=mask)
        output = output.transpose(1, 2).reshape(b * s, self.embed_dim)
        return self.out(output).reshape(b, s, self.embed_dim), None


def replace(parent, name, module):
    owner, _, child = name.rpartition(".")
    (parent.get_submodule(owner) if owner else parent)._modules[child] = module


def lower_bev_backbone(backbone, precision, prefix, extension):
    for i, block in enumerate(backbone.blocks):
        children = list(block.named_children())
        for (name, module), following in zip(children, children[1:] + [(None, None)]):
            if isinstance(module, torch.nn.Conv2d):
                bn = following[1] if isinstance(following[1], torch.nn.BatchNorm2d) else None
                block._modules[name] = LoweredConv2d(module, bn, precision,
                                                     prefix + "blocks." + str(i) + "." + name, extension)
                if bn is not None:
                    block._modules[following[0]] = torch.nn.Identity()
    for i, deblock in enumerate(backbone.deblocks):
        first = deblock[0]
        label = prefix + "deblocks." + str(i) + ".0"
        if isinstance(first, torch.nn.ConvTranspose2d):
            deblock[0] = LoweredDeconv2d(first, precision, label, extension)
        elif isinstance(first, torch.nn.Conv2d):
            deblock[0] = LoweredConv2d(first, None, precision, label, extension)
        else:
            raise ValueError("Unexpected deblock operator")
        deblock[1].float()


def lower_sparse_backbone(backbone, precision, extension):
    from spconv.pytorch.conv import SparseConvolution
    from src.pipeline.sparse_lowering import LoweredSparseConv
    for name, module in list(backbone.named_modules()):
        if isinstance(module, SparseConvolution):
            replace(backbone, name, LoweredSparseConv(module, precision, "backbone_3d." + name, extension))


def lower_dsvt_backbone(backbone, precision, extension):
    for name, module in list(backbone.named_modules()):
        if isinstance(module, torch.nn.MultiheadAttention):
            replace(backbone, name, LoweredMultiheadAttention(module, precision, "backbone_3d." + name, extension))
    for name, module in list(backbone.named_modules()):
        if type(module) is torch.nn.Linear:
            replace(backbone, name, LoweredLinear(module, precision, "backbone_3d." + name, extension))


def base_wrapper(spec, root, manifest_path):
    from src.pipeline.configurations import CONFIGURATIONS
    if spec not in CONFIGURATIONS:
        raise ValueError("Unregistered configuration")
    if spec["id"] == "pointpillars_kitti":
        from src.pipeline.pointpillars import PointPillarsPilot
        wrapper = PointPillarsPilot(Path(root).resolve(), (Path("weights") / spec["checkpoint"]).resolve())
    elif spec["id"] == "pointpillars_nuscenes":
        from src.pipeline.nuscenes import PointPillarsNuScenes
        wrapper = PointPillarsNuScenes(manifest_path, "fp32")
    elif spec["id"] == "second_kitti":
        from src.pipeline.second import SecondKitti
        wrapper = SecondKitti(Path(root).resolve(), "fp32")
    else:
        from src.pipeline.dsvt import DSVTKitti
        wrapper = DSVTKitti(Path(root).resolve(), "fp32")
    for hook in getattr(wrapper, "validation_hooks", ()):
        hook.remove()
    wrapper.validation_hooks = []
    return wrapper


def lowered_wrapper(spec, precision, root, extension=None, manifest_path=None, activation_amax=None):
    """Build one tier; with activation_amax the frozen training ranges are applied."""
    if precision not in FAMILY_TIERS[spec["id"]]:
        raise ValueError("Tier is not part of this lowered family")
    wrapper = base_wrapper(spec, root, manifest_path)
    model = wrapper.model
    if spec["pipeline"] == "second":
        lower_sparse_backbone(model.backbone_3d, precision, extension)
    elif spec["pipeline"] == "dsvt":
        lower_dsvt_backbone(model.backbone_3d, precision, extension)
    lower_bev_backbone(model.backbone_2d, precision, "backbone_2d.", extension)
    ops = lowered_ops(model)
    names = [op.name for op in ops]
    if len(ops) != WEIGHTED_OPERATORS[spec["id"]] or len(set(names)) != len(names):
        raise ValueError("Unexpected lowered operator coverage: " + str(len(ops)))
    if activation_amax is not None:
        if set(activation_amax) != {op.name for op in ops if not op.frozen}:
            raise ValueError("Frozen activation ranges do not match the lowered operators")
        for op in ops:
            if not op.frozen:
                op.freeze(activation_amax[op.name])
    wrapper.precision = precision
    wrapper.report = {**getattr(wrapper, "report", {}), "backend": "lowered-GEMM/" + precision,
                      "production_diagnostic_hooks": False}
    return wrapper


def lowered_family_from_setup(setup_path, precision):
    """Rebuild one tier from a passed, hash-pinned lowered-family setup record."""
    import json
    from src.data.kitti_manifest import sha256
    from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
    from src.pipeline.matrix_lowering import load_packed_fp4
    setup_path = Path(setup_path)
    record = json.loads(setup_path.read_text())
    spec = next((s for s in CONFIGURATIONS if s["id"] == record.get("configuration")), None)
    if (record.get("status") != "passed" or record.get("kind") != "lowered_matched_family" or spec is None
            or record["precisions"] != list(FAMILY_TIERS[spec["id"]]) or precision not in record["precisions"]
            or record["weighted_operators_per_tier"] != WEIGHTED_OPERATORS[spec["id"]] or record["weighted_fallbacks"]):
        raise ValueError("Passed complete lowered-family setup required")
    if (record["checkpoint_sha256"] != spec["checkpoint_sha256"] or record["config_sha256"] != spec["config_sha256"]
            or record["dataset_config_sha256"] != DATASET_CONFIG_HASHES[spec["dataset_config"]]
            or record["openpcdet_commit"] != OPENPCDET_COMMIT):
        raise ValueError("Pinned configuration changed")
    for name, expected in {**record["implementation_sha256"], **record["linked_evidence_sha256"]}.items():
        if sha256(Path(name)) != expected:
            raise ValueError("Frozen lowered-family evidence changed: " + name)
    manifest_path = Path(record["manifest_path"])
    if sha256(manifest_path) != record["manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    manifest = json.loads(manifest_path.read_text())
    ids = record["calibration_ids"]
    heldout = set().union(*(set(manifest["roles"].get(role, [])) for role in
                            ("full_validation", "controller_validation", "controller_test")))
    if (ids != manifest["roles"]["calibration"] or len(ids) != 100 or len(set(ids)) != 100
            or not set(ids) <= set(manifest["roles"]["controller_train"]) or set(ids) & heldout):
        raise ValueError("Frozen training-only calibration required")
    extension = load_packed_fp4(record["extension_cache"]) if precision == "fp4" else None
    amax = record["activation_amax"].get(precision)
    wrapper = lowered_wrapper(spec, precision, Path("data/kitti"), extension,
                              manifest_path if spec["dataset"] == "nuscenes" else None, amax)
    if sha256(wrapper.checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    wrapper.report.update(setup_sha256=sha256(setup_path), normalization=record["normalization"])
    return wrapper
