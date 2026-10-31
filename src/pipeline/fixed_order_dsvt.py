"""Deterministic DSVT encoder for every DSVT tier (approved 2026-10-31, W5 option 1).

Upstream DynamicVoxelVFE averages points per voxel with torch_scatter.scatter_mean, whose float
atomics sum in a different order on every run; quantized tiers amplify that ~1e-5 change past the
fixed stability ceilings. Here the same mean is summed in a fixed order (stable sort by voxel,
torch.segment_reduce). scatter_max stays upstream (max is exact in any order). Diagnostic:
scripts/diagnose_dsvt_determinism.py (bitwise repeatable in all tiers; VFE +0.14 ms median).
Pinned modules stay unchanged: the swap is installed at run time, every DSVT record produced on it
is stamped, and the top-level dispatcher refuses DSVT evidence without the stamp.
"""
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.order_free_harness import study_harness_from_spec as order_free_harness_from_spec
from src.pipeline.study_backends import verify_record

ENCODER_MEAN = "fixed-order per-voxel sum (stable sort by voxel, torch.segment_reduce), then divide by count"
SOURCES = ("src/pipeline/fixed_order_dsvt.py", "scripts/run_fixed_order_dsvt.py")


class FixedOrderScatter:
    """Drop-in for the torch_scatter functions DynamicVoxelVFE and PFNLayerV2 call."""

    @staticmethod
    def scatter_mean(src, index, dim=0):
        if dim != 0 or index.dim() != 1:
            raise ValueError("Only the DynamicVoxelVFE per-voxel mean is supported")
        counts = torch.bincount(index)
        sums = torch.segment_reduce(src[torch.argsort(index, stable=True)], "sum", lengths=counts, axis=0)
        return sums / counts.clamp_min(1).unsqueeze(1).to(src.dtype)

    @staticmethod
    def scatter_max(*args, **kwargs):
        import torch_scatter
        return torch_scatter.scatter_max(*args, **kwargs)


def install():
    import pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe as vfe
    vfe.torch_scatter = FixedOrderScatter


def installed():
    import pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe as vfe
    return vfe.torch_scatter is FixedOrderScatter


def stamp(path):
    """Mark a record produced with the fixed-order encoder installed."""
    if not installed():
        raise RuntimeError("Fixed-order DSVT encoder is not installed")
    path = Path(path)
    record = json.loads(path.read_text())
    record["dsvt_encoder_mean"] = ENCODER_MEAN
    record.setdefault("implementation_sha256", {}).update({name: sha256(Path(name)) for name in SOURCES})
    path.write_text(json.dumps(record, indent=2) + "\n")


def evidence_is_fixed(evidence):
    """A DSVT cell's evidence (lowered family setup, or native accuracy) must carry the stamp."""
    record, _ = verify_record(evidence["source"], evidence["source_sha256"])
    if "family" in evidence:
        record, _ = verify_record(record["evidence"]["setup"]["path"], record["evidence"]["setup"]["sha256"])
    return record.get("dsvt_encoder_mean") == ENCODER_MEAN


def study_harness_from_spec(spec, precision, root, evidence):
    """Top-level active dispatcher: DSVT runs on the fixed-order encoder; everything else unchanged."""
    if spec["pipeline"] == "dsvt":
        install()
        if not evidence_is_fixed(evidence):
            raise ValueError("DSVT evidence was not produced on the fixed-order encoder")
    harness = order_free_harness_from_spec(spec, precision, root, evidence)
    if spec["pipeline"] == "dsvt":
        harness.wrapper.report["dsvt_encoder_mean"] = ENCODER_MEAN
    return harness
