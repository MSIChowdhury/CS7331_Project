"""Fixed trained DSVT/KITTI inference; labels never enter the model."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.kitti_manifest import sha256

TRAINING_RUN = Path("experiments/phase_a_setup/2026-10-03-dsvt-full-training")

class DSVTKitti:
    def __init__(self, root, precision="fp32"):
        import json
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network
        from pcdet.utils import common_utils

        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("Only native FP32/FP16/BF16 are implemented")
        self.root = Path(root)
        self.precision = precision
        self.report = json.loads((TRAINING_RUN / "completion_review.json").read_text())
        config_path = TRAINING_RUN / "training_config.yaml"
        self.checkpoint = Path(self.report["checkpoint"])
        manifest = json.loads((TRAINING_RUN / "data_manifest.json").read_text())
        if (self.report["status"] != "completed" or self.report["epochs"] != 80
                or sha256(self.checkpoint) != self.report["checkpoint_sha256"]
                or sha256(config_path) != manifest["recipe"]["config_sha256"]):
            raise ValueError("Completed fixed checkpoint/configuration provenance changed")
        self.config = cfg_from_yaml_file(str(config_path), EasyDict())
        self.dataset = DatasetTemplate(self.config.DATA_CONFIG, self.config.CLASS_NAMES,
                                       training=False, root_path=self.root)
        self.model = build_network(self.config.MODEL, len(self.config.CLASS_NAMES), self.dataset)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if state["epoch"] != 80 or state["it"] != 74240:
            raise ValueError("Only the fixed epoch-80 checkpoint can be evaluated")
        self.model.load_state_dict(state["model_state"], strict=True)
        self.model.cuda().eval()
        self.execution = {}
        if precision != "fp32":
            self.model.backbone_3d.to(dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            self.model.backbone_2d.to(dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            self.model.backbone_3d.register_forward_pre_hook(self._cast_voxels)
            # Upstream forms positional coordinates in FP32 independently of feature dtype.
            # Cast at each learned position-embedding input, without editing model math.
            for module in self.model.backbone_3d.modules():
                if module.__class__.__name__ == "PositionEmbeddingLearned":
                    module.register_forward_pre_hook(self._cast_position)
            self.model.dense_head.register_forward_pre_hook(self._cast_head)
        self.validation_hooks = []
        self.validation_hooks.append(self.model.vfe.register_forward_hook(self._capture("vfe", "voxel_features", torch.float32)))
        dtype = {"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}[precision]
        self.validation_hooks.append(self.model.backbone_3d.register_forward_hook(self._capture("backbone_3d", "pillar_features", dtype)))
        self.validation_hooks.append(self.model.backbone_2d.register_forward_hook(self._capture("backbone_2d", "spatial_features_2d", dtype)))
        self.validation_hooks.append(self.model.dense_head.register_forward_pre_hook(self._verify_head))

    @staticmethod
    def _cast_voxels(module, inputs):
        inputs[0]["voxel_features"] = inputs[0]["voxel_features"].to(dtype=next(module.parameters()).dtype)

    @staticmethod
    def _cast_position(module, inputs):
        return (inputs[0].to(dtype=next(module.parameters()).dtype),)

    @staticmethod
    def _cast_head(module, inputs):
        inputs[0]["spatial_features_2d"] = inputs[0]["spatial_features_2d"].float()

    def _verify_head(self, module, inputs):
        tensor = inputs[0]["spatial_features_2d"]
        if tensor.dtype != torch.float32:
            raise ValueError("Detection head must receive FP32 features")
        self.execution["head_input"] = {"dtype": str(tensor.dtype), "cuda": tensor.is_cuda}

    def _capture(self, stage, field, dtype):
        def hook(module, inputs, output):
            value = output[field]
            if value.dtype != dtype or not value.is_cuda or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid native features/dtype at " + stage)
            self.execution[stage] = {"dtype": str(value.dtype), "cuda": value.is_cuda}
        return hook

    def load_frame(self, frame):
        from pcdet.utils.calibration_kitti import Calibration
        path = self.root / "training"
        points = np.fromfile(path / "velodyne" / (frame + ".bin"), dtype=np.float32).reshape(-1, 4)
        calib = Calibration(path / "calib" / (frame + ".txt"))
        with Image.open(path / "image_2" / (frame + ".png")) as image:
            shape = np.array([image.height, image.width], dtype=np.int32)
        return {"points": points, "frame_id": frame, "calib": calib, "image_shape": shape}

    def run(self, raw):
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        from pcdet.models import load_data_to_gpu
        points = raw["points"]
        if self.config.DATA_CONFIG.FOV_POINTS_ONLY:
            points = points[KittiDataset.get_fov_flag(
                raw["calib"].lidar_to_rect(points[:, :3]), raw["image_shape"], raw["calib"])]
        prepared = self.dataset.prepare_data({"points": points.copy(), "frame_id": raw["frame_id"]})
        if any(key.startswith("gt_") for key in prepared):
            raise ValueError("Ground truth entered inference")
        batch = self.dataset.collate_batch([prepared])
        load_data_to_gpu(batch)
        predictions, _ = self.model(batch)
        return predictions
