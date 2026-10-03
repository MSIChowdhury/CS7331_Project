"""Acquire and smoke-test official SECOND/KITTI in OpenPCDet. Setup only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import gdown
import numpy as np
from PIL import Image
import torch

SOURCE_ID = "1-01zsPOsqanZQqIIyy7FpNXStL3y4jdR"
SHA256 = "33e337b9ad2c2efad974f4827045551ffad272c7df3de8d44bee174f7e2d5136"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/second_kitti.pth"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, checkpoint, output = args.root.resolve(), args.checkpoint.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(".download")
        gdown.download(id=SOURCE_ID, output=str(temporary), quiet=False)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Downloaded checkpoint hash mismatch")
        temporary.replace(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Checkpoint hash mismatch")
    manifest = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    frames = manifest["evaluation_ids"][:3]
    # Validate every file used in these smoke frames before loading data.
    for item in manifest["files"]:
        if Path(item["path"]).stem in frames:
            if hashlib.sha256((root/item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("KITTI input hash mismatch: "+item["path"])
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.calibration_kitti import Calibration
    config_path = Path("/opt/OpenPCDet/tools/cfgs/kitti_models/second.yaml")
    previous = Path.cwd()
    try:
        os.chdir("/opt/OpenPCDet/tools")
        cfg = EasyDict()
        cfg_from_yaml_file(str(config_path), cfg)
    finally:
        os.chdir(previous)
    torch.manual_seed(7331)
    torch.set_num_threads(1)
    dataset = DatasetTemplate(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=root)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    unexpected = sorted(set(state)-set(model.state_dict()))
    if unexpected:
        raise ValueError(f"Unexpected checkpoint keys: {unexpected}")
    # Use upstream spconv 1.x -> 2.x layout conversion, require complete coverage.
    expected, loaded = model._load_state_dict(state, strict=True)
    missing = sorted(set(expected)-set(loaded))
    if missing:
        raise ValueError(f"Missing checkpoint keys: {missing}")
    model.cuda().eval()
    backbone_execution = {}
    def capture(stage, field):
        def hook(module, inputs, output):
            value = output[field]
            if stage == "backbone_3d":
                value = value.features
            if not value.is_cuda or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid CUDA backbone features at " + stage)
            backbone_execution[stage] = {"dtype": str(value.dtype), "cuda": value.is_cuda}
        return hook
    model.backbone_3d.register_forward_hook(capture("backbone_3d", "encoded_spconv_tensor"))
    model.backbone_2d.register_forward_hook(capture("backbone_2d", "spatial_features_2d"))
    if args.backbone_precision == "fp16":
        model.backbone_3d.half()
        model.backbone_2d.half()
        def cast_voxels(module, inputs):
            inputs[0]["voxel_features"] = inputs[0]["voxel_features"].half()
        def cast_head(module, inputs):
            inputs[0]["spatial_features_2d"] = inputs[0]["spatial_features_2d"].float()
        model.backbone_3d.register_forward_pre_hook(cast_voxels)
        model.dense_head.register_forward_pre_hook(cast_head)
    results = []
    for frame in frames:
        data_root = root/"training"
        points = np.fromfile(data_root/"velodyne"/(frame+".bin"), dtype=np.float32).reshape(-1,4)
        calib = Calibration(data_root/"calib"/(frame+".txt"))
        with Image.open(data_root/"image_2"/(frame+".png")) as image:
            shape = np.array([image.height, image.width], dtype=np.int32)
        if cfg.DATA_CONFIG.get("FOV_POINTS_ONLY", False):
            points = points[KittiDataset.get_fov_flag(calib.lidar_to_rect(points[:,:3]), shape, calib)]
        data = dataset.prepare_data({"points": points.copy(), "frame_id": frame})
        batch = dataset.collate_batch([data])
        load_data_to_gpu(batch)
        with torch.inference_mode():
            predictions, _ = model(batch)
        torch.cuda.synchronize()
        pred = predictions[0]
        for key in ("pred_boxes", "pred_scores"):
            if not torch.isfinite(pred[key]).all():
                raise ValueError("Nonfinite predictions")
        n = len(pred["pred_scores"])
        if pred["pred_boxes"].shape != (n,7) or len(pred["pred_labels"]) != n:
            raise ValueError("Prediction shape mismatch")
        if n == 0 or not ((pred["pred_labels"] >= 1) & (pred["pred_labels"] <= len(cfg.CLASS_NAMES))).all():
            raise ValueError("Empty or invalid smoke predictions")
        expected_dtype = "torch.float16" if args.backbone_precision == "fp16" else "torch.float32"
        if any(value["dtype"] != expected_dtype for value in backbone_execution.values()):
            raise ValueError("Backbone dtype does not match requested precision")
        results.append({"frame": frame, "detections": n, "status": "passed",
                        "backbone_execution": dict(backbone_execution)})
    record = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        pipeline="second", dataset="kitti", precision=args.backbone_precision,
        backend="pytorch/spconv", precision_scope="Both sparse 3D and dense 2D backbones; VFE/head remain FP32",
        kind="setup_smoke",
        gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
        checkpoint_sha256=SHA256, checkpoint_bytes=checkpoint.stat().st_size,
        source=f"https://drive.google.com/file/d/{SOURCE_ID}/view",
        config=str(config_path), config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        openpcdet_commit=manifest["openpcdet_commit"], strict_weight_coverage=len(loaded),
        conversion="Upstream _load_state_dict spconv layout conversion; no missing/unexpected keys",
        frames=results, accuracy="not evaluated", latency="not benchmarked",
        native_quantization="FP16 typed CUDA execution verified; other tiers unverified" if args.backbone_precision == "fp16" else "unverified", training="none")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))

if __name__ == "__main__":
    main()
