"""Per-operator-provable native DSVT FP16/BF16 path (W6, approved 2026-10-31: "Prove native path").

The native DSVT cells (DSVTKitti, typed PyTorch backbones) run nn.MultiheadAttention, whose Q/K/V/output
projections execute inside one functional call and cannot be attributed per operator. Here each attention
module is replaced by explicit F.linear projections in the tier dtype around the same scaled-dot-product
attention (tier dtype), and every weighted backbone operator (32 attention projections, 16 FFN and
16 position-embedding linears, 12 dense convolutions, 2 transposed convolutions; the lowered family's
78-operator convention) runs inside an NVTX range "bmq_native_<tier>:<operator>". Ranges stay in the
production path (as in the lowered families). Weights, normalization (backbone BatchNorm/LayerNorm in the
tier dtype, as before), VFE and head (FP32) are unchanged. Arithmetic may differ from the fused module in the
last bits, so accuracy is re-run. Installed at run time; records produced on it are stamped and the
dispatcher requires the stamp.
"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from src.data.kitti_manifest import sha256

ATTENTION = "explicit F.linear Q/K/V/output projections + scaled_dot_product_attention in the tier dtype; NVTX per operator"
SOURCES = ("src/pipeline/native_dsvt.py", "scripts/run_native_dsvt.py")
OPERATORS = 78
ORIGINAL = {}


# Hooks must return None: a returned value would replace the module's inputs/outputs, and
# nvtx.range_push/range_pop return the (possibly zero) stack depth.
def push(label):
    def hook(module, inputs):
        torch.cuda.nvtx.range_push(label)
    return hook


def pop(module, inputs, output):
    torch.cuda.nvtx.range_pop()


def ranged(label, fn, *args):
    with torch.cuda.nvtx.range(label):
        return fn(*args)


class ProjectedAttention(torch.nn.Module):
    """nn.MultiheadAttention(batch_first) with each weighted projection as its own typed GEMM."""
    def __init__(self, mha, label):
        super().__init__()
        if (not mha.batch_first or not mha._qkv_same_embed_dim or mha.in_proj_bias is None
                or mha.bias_k is not None or mha.add_zero_attn or mha.dropout):
            raise ValueError("Only inference batch-first packed-projection attention is supported")
        e, w, b = mha.embed_dim, mha.in_proj_weight, mha.in_proj_bias
        self.heads, self.embed_dim, self.label = mha.num_heads, e, label
        self.projections = {"in_proj_q": (w[:e], b[:e]), "in_proj_k": (w[e:2 * e], b[e:2 * e]),
                            "in_proj_v": (w[2 * e:], b[2 * e:]),
                            "out_proj": (mha.out_proj.weight, mha.out_proj.bias)}
        self.mha = mha

    def project(self, name, x):
        weight, bias = self.projections[name]
        return ranged(self.label + "." + name, F.linear, x, weight, bias)

    def split(self, name, x):
        b, s, _ = x.shape
        return self.project(name, x).reshape(b, s, self.heads, -1).transpose(1, 2)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None):
        if attn_mask is not None:
            raise ValueError("DSVT passes only key padding masks")
        b, s, _ = query.shape
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        output = F.scaled_dot_product_attention(self.split("in_proj_q", query), self.split("in_proj_k", key),
                                                self.split("in_proj_v", value), attn_mask=mask)
        output = output.transpose(1, 2).reshape(b * s, self.embed_dim)
        return self.project("out_proj", output).reshape(b, s, self.embed_dim), None


def instrument(wrapper):
    """Replace attention and range every weighted backbone operator; returns the operator names."""
    model, tier = wrapper.model, wrapper.precision
    prefix = "bmq_native_" + tier + ":"
    names = []
    for name, module in list(model.backbone_3d.named_modules()):
        if isinstance(module, torch.nn.MultiheadAttention):
            label = "backbone_3d." + name
            owner, _, child = name.rpartition(".")
            model.backbone_3d.get_submodule(owner)._modules[child] = ProjectedAttention(module, prefix + label)
            names += [label + "." + p for p in ("in_proj_q", "in_proj_k", "in_proj_v", "out_proj")]
    weighted = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)
    for stage in ("backbone_3d", "backbone_2d"):
        for name, module in getattr(model, stage).named_modules():
            if type(module) in weighted:
                label = stage + "." + name
                module.register_forward_pre_hook(push(prefix + label))
                module.register_forward_hook(pop)
                names.append(label)
    if len(names) != OPERATORS or len(set(names)) != OPERATORS:
        raise ValueError("Unexpected native DSVT weighted operator coverage: " + str(len(names)))
    wrapper.native_operators = names
    wrapper.report = {**wrapper.report, "native_attention": ATTENTION}
    return names


def install():
    from src.pipeline.dsvt import DSVTKitti
    if ORIGINAL:
        return
    ORIGINAL["init"] = DSVTKitti.__init__
    def init(self, root, precision="fp32"):
        ORIGINAL["init"](self, root, precision)
        if precision in ("fp16", "bf16"):
            instrument(self)
    DSVTKitti.__init__ = init


def uninstall():
    from src.pipeline.dsvt import DSVTKitti
    if ORIGINAL:
        DSVTKitti.__init__ = ORIGINAL.pop("init")


def installed():
    return bool(ORIGINAL)


def stamp(path):
    if not installed():
        raise RuntimeError("Native DSVT explicit-projection path is not installed")
    path = Path(path)
    record = json.loads(path.read_text())
    record["dsvt_native_attention"] = ATTENTION
    record.setdefault("implementation_sha256", {}).update({name: sha256(Path(name)) for name in SOURCES})
    path.write_text(json.dumps(record, indent=2) + "\n")
