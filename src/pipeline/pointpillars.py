"""Fixed-checkpoint PointPillars with explicit, complete pilot stage boundaries."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

STAGES = ("pillarize", "pfn", "backbone", "head_nms")


class PointPillarsPilot:
    def __init__(self, root: Path, checkpoint: Path):
        from pcdet.config import cfg, cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network
        from pcdet.utils import common_utils

        self.root = root
        self.checkpoint = checkpoint
        previous = Path.cwd()
        try:
            os.chdir("/opt/OpenPCDet/tools")
            cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg)
        finally:
            os.chdir(previous)
        self.config = cfg
        self.dataset = DatasetTemplate(cfg.DATA_CONFIG, cfg.CLASS_NAMES,
                                       training=False, root_path=root)
        logger = common_utils.create_logger()
        self.model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), self.dataset)
        # Only load the official checkpoint recorded by prepare_pilot_data.py.
        # OpenPCDet's legacy loader uses pickle; explicitly scope the trusted load.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model_state"], strict=True)
        self.model.cuda().eval()
        self.engine = None

    def load_frame(self, frame_id):
        from pcdet.utils.calibration_kitti import Calibration
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset

        path = self.root / "training"
        points = np.fromfile(path / "velodyne" / f"{frame_id}.bin", dtype=np.float32)
        points = points.reshape(-1, 4)
        calibration = Calibration(path / "calib" / f"{frame_id}.txt")
        with Image.open(path / "image_2" / f"{frame_id}.png") as image:
            shape = np.array([image.height, image.width], dtype=np.int32)
        # Match the pinned KITTI config's FOV_POINTS_ONLY behavior. Disk reads
        # are excluded from timing; this geometric filtering is included.
        return dict(points=points, frame_id=frame_id, calib=calibration,
                    image_shape=shape, fov_filter=KittiDataset.get_fov_flag)

    def pillarize(self, raw):
        from pcdet.models import load_data_to_gpu

        points = raw["points"]
        if self.config.DATA_CONFIG.get("FOV_POINTS_ONLY", False):
            rect = raw["calib"].lidar_to_rect(points[:, :3])
            points = points[raw["fov_filter"](rect, raw["image_shape"], raw["calib"])]
        prepared = self.dataset.prepare_data(dict(points=points.copy(),
                                                   frame_id=raw["frame_id"]))
        batch = self.dataset.collate_batch([prepared])
        load_data_to_gpu(batch)
        return batch

    def pfn(self, batch):
        return self.model.map_to_bev_module(self.model.vfe(batch))

    def backbone(self, batch):
        if self.engine is None:
            return self.model.backbone_2d(batch)
        batch["spatial_features_2d"] = self.engine(batch["spatial_features"])
        return batch

    def head_nms(self, batch):
        batch = self.model.dense_head(batch)
        return self.model.post_processing(batch)[0]

    def run(self, raw, skip=None, cached=None):
        value = raw
        for stage in STAGES:
            if skip == stage:
                value = cached[stage]
                value = dict(value) if isinstance(value, dict) else value
            else:
                value = getattr(self, stage)(dict(value))
        return value

    def cache_stages(self, raw):
        value = raw
        outputs = {}
        for stage in STAGES:
            value = getattr(self, stage)(dict(value))
            outputs[stage] = dict(value) if isinstance(value, dict) else value
        torch.cuda.synchronize()
        return outputs
