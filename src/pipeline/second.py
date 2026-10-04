"""Pinned OpenPCDet SECOND/KITTI with native backbone precision boundaries."""
import os
from pathlib import Path
import torch
from easydict import EasyDict
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, check_artifact
from src.pipeline.pointpillars import PointPillarsPilot


class SecondKitti(PointPillarsPilot):
    def __init__(self, root, precision="fp16"):
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network

        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("SECOND supports FP32/FP16/BF16 dtype probes only; support must be verified")
        self.root, self.precision = Path(root), precision
        self.spec = next(s for s in CONFIGURATIONS if s["id"] == "second_kitti")
        self.checkpoint = Path("weights") / self.spec["checkpoint"]
        config_path = Path("/opt/OpenPCDet/tools/cfgs") / self.spec["config"]
        dataset_path = config_path.parent.parent / "dataset_configs" / self.spec["dataset_config"]
        for path, expected in ((self.checkpoint, self.spec["checkpoint_sha256"]),
                               (config_path, self.spec["config_sha256"]),
                               (dataset_path, DATASET_CONFIG_HASHES[self.spec["dataset_config"]])):
            if check_artifact(path, expected)["status"] != "passed":
                raise ValueError("Pinned SECOND artifact changed: " + str(path))
        previous = Path.cwd()
        try:
            os.chdir("/opt/OpenPCDet/tools")
            self.config = cfg_from_yaml_file(str(config_path), EasyDict())
        finally:
            os.chdir(previous)
        self.dataset = DatasetTemplate(self.config.DATA_CONFIG, self.config.CLASS_NAMES,
                                       training=False, root_path=self.root)
        self.model = build_network(self.config.MODEL, len(self.config.CLASS_NAMES), self.dataset)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)["model_state"]
        if set(state) - set(self.model.state_dict()):
            raise ValueError("Unexpected SECOND checkpoint keys")
        expected, loaded = self.model._load_state_dict(state, strict=True)
        if set(expected) - set(loaded):
            raise ValueError("Incomplete SECOND weight loading")
        self.model.cuda().eval()
        self.engine = None
        self.execution = {}
        self.report = {"checkpoint_sha256": sha256(self.checkpoint)}
        if precision != "fp32":
            self.model.backbone_3d.to(dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            self.model.backbone_2d.to(dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            self.model.backbone_3d.register_forward_pre_hook(self._cast_voxels)
            self.model.dense_head.register_forward_pre_hook(self._cast_head)
        dtype = {"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}[precision]
        self.validation_hooks = []
        self.validation_hooks.append(self.model.vfe.register_forward_hook(self._capture("vfe", "voxel_features", torch.float32)))
        self.validation_hooks.append(self.model.backbone_3d.register_forward_hook(self._capture("backbone_3d", "encoded_spconv_tensor", dtype)))
        self.validation_hooks.append(self.model.backbone_2d.register_forward_hook(self._capture("backbone_2d", "spatial_features_2d", dtype)))
        self.validation_hooks.append(self.model.dense_head.register_forward_pre_hook(self._verify_head))

    @staticmethod
    def _cast_voxels(module, inputs):
        inputs[0]["voxel_features"] = inputs[0]["voxel_features"].to(dtype=next(module.parameters()).dtype)

    @staticmethod
    def _cast_head(module, inputs):
        inputs[0]["spatial_features_2d"] = inputs[0]["spatial_features_2d"].float()

    def _verify_head(self, module, inputs):
        tensor = inputs[0]["spatial_features_2d"]
        if tensor.dtype != torch.float32 or not tensor.is_cuda:
            raise ValueError("SECOND detection head must receive CUDA FP32 features")
        self.execution["head_input"] = {"dtype": str(tensor.dtype), "cuda": tensor.is_cuda}

    def _capture(self, stage, field, dtype):
        def hook(module, inputs, output):
            value = output[field]
            if stage == "backbone_3d":
                value = value.features
            if value.dtype != dtype or not value.is_cuda or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid native SECOND features at " + stage)
            self.execution[stage] = {"dtype": str(value.dtype), "cuda": value.is_cuda}
        return hook

    def pillarize(self, raw):
        batch = super().pillarize(raw)
        if any(key.startswith("gt_") for key in batch):
            raise ValueError("Ground truth entered SECOND inference")
        return batch

    def pfn(self, batch):
        return self.model.vfe(batch)

    def backbone(self, batch):
        return self.model.backbone_2d(self.model.map_to_bev_module(self.model.backbone_3d(batch)))
