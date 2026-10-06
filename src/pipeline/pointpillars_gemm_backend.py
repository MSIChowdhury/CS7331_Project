"""Candidate matched PointPillars deployment with no weighted INT8 fallbacks.

Three TRT blocks; non-overlapping deconvolutions use the established GEMM
lowering. nuScenes' first branch is a downsampling Conv2d, compiled separately.
Deployment conversions, stream coordination, concatenation and FP32 BN remain
inside forward. This candidate is not automatically a reviewed study backend.
"""
import copy
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def validate_topology(original, dataset):
    if dataset not in ("kitti", "nuscenes") or len(original.blocks) != 3 or len(original.deblocks) != 3:
        raise ValueError("Pinned PointPillars three-branch topology required")
    counts = [sum(isinstance(m, torch.nn.Conv2d) for m in b.modules()) for b in original.blocks]
    if counts != [4, 6, 6]:
        raise ValueError("Pinned 4/6/6 weighted block topology required")
    for i, branch in enumerate(original.deblocks):
        if len(branch) != 3 or not isinstance(branch[1], torch.nn.BatchNorm2d) or not isinstance(branch[2], torch.nn.ReLU):
            raise ValueError("Expected weighted/BatchNorm/ReLU deblock")
        expected = torch.nn.Conv2d if dataset == "nuscenes" and i == 0 else torch.nn.ConvTranspose2d
        if not isinstance(branch[0], expected):
            raise ValueError("Unexpected downsampling/upsampling branch")
        op = branch[0]
        if (op.groups != 1 or op.kernel_size != op.stride or op.padding != (0, 0)
                or op.dilation != (1, 1) or (isinstance(op, torch.nn.ConvTranspose2d) and op.output_padding != (0, 0))):
            raise ValueError("Non-overlapping branch geometry required")


class PointPillarsDenseGemm(torch.nn.Module):
    def __init__(self, original, dataset, precision, blocks, downsample, scales):
        super().__init__()
        validate_topology(original, dataset)
        if precision not in ("fp16", "int8") or len(blocks) != 3 or len(scales) != 3:
            raise ValueError("Matched FP16/INT8 family with three block paths/scales required")
        if (dataset == "nuscenes") != (downsample is not None):
            raise ValueError("nuScenes alone requires downsampling engine")
        self.precision = precision
        self.engines = [TensorRTBackbone(path) for path in blocks]
        self.downsample = TensorRTBackbone(downsample) if downsample else None
        self.deblocks = torch.nn.ModuleDict()
        for i, branch in enumerate(original.deblocks):
            if isinstance(branch[0], torch.nn.ConvTranspose2d):
                self.deblocks[str(i)] = torch.nn.Sequential(
                    NonOverlapDeconv(branch[0], precision, scales[i], "deblocks."+str(i)+".0"),
                    copy.deepcopy(branch[1]).float().eval(), copy.deepcopy(branch[2]))
        self.num_bev_features = original.num_bev_features

    def forward(self, batch):
        value = batch["spatial_features"].float()
        branches = []
        for i, engine in enumerate(self.engines):
            with torch.cuda.nvtx.range("bmq_pointpillars_dense_block_"+self.precision+":blocks."+str(i)):
                value = engine(value)
            if self.downsample is not None and i == 0:
                with torch.cuda.nvtx.range("bmq_pointpillars_dense_block_"+self.precision+":deblocks.0"):
                    branches.append(self.downsample(value))
            else:
                with torch.cuda.nvtx.range("bmq_pointpillars_deconv_"+self.precision+":deblocks."+str(i)+".0"):
                    branches.append(self.deblocks[str(i)](value))
        batch["spatial_features_2d"] = torch.cat(branches, dim=1)
        return batch


def pointpillars_gemm_from_setup(setup_path, precision):
    setup_path = Path(setup_path)
    record = json.loads(setup_path.read_text())
    if (record["status"] != "passed" or record["pipeline"] != "pointpillars"
            or record["precisions"] != ["fp16", "int8"]
            or record["total_weighted_operator_count"] != 19 or record["weighted_fallbacks"]
            or precision not in record["precisions"]):
        raise ValueError("Passed matched 19-operator candidate required")
    for name, expected in {**record["implementation_sha256"], **record["linked_evidence_sha256"]}.items():
        if sha256(Path(name)) != expected:
            raise ValueError("Frozen candidate evidence changed: "+name)
    manifest_path = Path(record["manifest_path"])
    if sha256(manifest_path) != record["manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    manifest = json.loads(manifest_path.read_text())
    ids = record["calibration_ids"]
    if (len(ids) != 100 or len(set(ids)) != 100 or ids != manifest["roles"]["calibration"]
            or not set(ids) <= set(manifest["roles"]["controller_train"])
            or set(ids) & set(manifest["roles"]["full_validation"])):
        raise ValueError("Frozen training-only calibration required")
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_"+record["dataset"])
    if (record["config_sha256"] != spec["config_sha256"] or record["openpcdet_commit"] != OPENPCDET_COMMIT
            or record["dataset_config_sha256"] != DATASET_CONFIG_HASHES[spec["dataset_config"]]):
        raise ValueError("Pinned configuration changed")
    if record["dataset"] == "kitti":
        wrapper = PointPillarsPilot(Path("data/kitti").resolve(), (Path("weights")/spec["checkpoint"]).resolve())
    else:
        wrapper = PointPillarsNuScenes(manifest_path, "fp32")
    if sha256(wrapper.checkpoint) != record["checkpoint_sha256"] or record["checkpoint_sha256"] != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    for hook in getattr(wrapper, "validation_hooks", ()):
        hook.remove()
    wrapper.validation_hooks = []
    def engine_path(entry, count):
        tier = entry["engines"][precision]
        if tier["coverage"]["native_convolution_layers"] != count or tier["coverage"]["fallback_layers"]:
            raise ValueError("Incomplete weighted engine coverage")
        for kind in ("engine", "inspector"):
            path = Path(tier[kind+"_path"])
            if sha256(path) != tier[kind+"_sha256"]:
                raise ValueError("Frozen "+kind+" changed")
        return Path(tier["engine_path"])
    blocks = [engine_path(row, count) for row, count in zip(record["blocks"], (4,6,6))]
    if len(record["blocks"]) != 3 or [r["block"] for r in record["blocks"]] != [0,1,2]:
        raise ValueError("All three ordered blocks required")
    downsample = engine_path(record["downsample"], 1) if record["dataset"] == "nuscenes" else None
    original = wrapper.model.backbone_2d
    replacement = PointPillarsDenseGemm(original, record["dataset"], precision, blocks,
                                       downsample, record["deconv_input_scales"]).eval()
    wrapper.model.backbone_2d = replacement
    wrapper.model.module_list = [replacement if m is original else m for m in wrapper.model.module_list]
    wrapper.precision = precision
    wrapper.report = {**getattr(wrapper, "report", {}),
        "backend": "TRT-blocks/GEMM-deblocks", "setup_sha256": sha256(setup_path),
        "normalization": record["normalization"], "production_diagnostic_hooks": False}
    return wrapper
