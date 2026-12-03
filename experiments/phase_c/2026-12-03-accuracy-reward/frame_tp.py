"""A (STATUS 2026-12-03, pre-registered): per-frame true positives of every PP KITTI controller trace, for the
accuracy-aware reward. GPU container (3D IoU kernel), seconds of GPU time.
  python experiments/phase_c/2026-12-03-accuracy-reward/frame_tp.py
TP_f(tier, role, frame, threshold): ground-truth objects of difficulty easy or moderate matched greedily by score to a
detection of the same class with 3D IoU >= 0.7 (Car) or 0.5 (Pedestrian, Cyclist). Detections do not depend on NMS
placement (checked), so cpu@t is used. Writes frame_tp.json."""
import json
import os
from pathlib import Path
import pickle
import numpy as np
import torch

HERE = Path(__file__).parent
TRACES = Path("experiments/phase_c/2026-11-21-f3-controller-inputs/traces")
TIERS, ROLES, THRESHOLDS = ("fp16", "bf16", "fp8", "int8", "fp4"), ("train", "validation", "test"), (0.3, 0.5, 0.7)
IOU = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}


def greedy_tp(pred, gt_boxes, gt_names, iou3d):
    order = np.argsort(-pred["score"])
    used, tp = np.zeros(len(gt_names), bool), 0
    if len(gt_names) == 0 or len(order) == 0:
        return 0
    ious = iou3d(torch.tensor(pred["boxes_lidar"][order], dtype=torch.float32).cuda(),
                 torch.tensor(gt_boxes, dtype=torch.float32).cuda()).cpu().numpy()
    for row, i in enumerate(order):
        ok = (gt_names == pred["name"][i]) & ~used
        if not ok.any():
            continue
        j = np.argmax(np.where(ok, ious[row], -1))
        if ious[row, j] >= IOU[pred["name"][i]]:
            used[j], tp = True, tp + 1
    return tp


def main():
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    previous = Path.cwd()
    os.chdir("/opt/OpenPCDet/tools")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg)
    os.chdir(previous)
    out, infos = {}, {}
    for tier in TIERS:
        for role in ROLES:
            d = TRACES / f"{tier}-controller_{role}"
            preds = pickle.load((d / "predictions.pkl").open("rb"))
            frames = [p["frame_id"] for p in preds["cpu@0.5"]]
            missing = [f for f in frames if f not in infos]
            if missing:
                ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
                for info in ds.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=missing):
                    a = info["annos"]
                    keep = np.array([n in IOU for n in a["name"]]) & (a["difficulty"][:len(a["name"])] >= 0) \
                        & (a["difficulty"][:len(a["name"])] <= 1)
                    n = int((a["name"] != "DontCare").sum())  # gt_boxes_lidar covers the non-DontCare objects
                    keep = keep[:n]
                    infos[info["point_cloud"]["lidar_idx"]] = (a["gt_boxes_lidar"][keep], a["name"][:n][keep])
            by = {t: {p["frame_id"]: p for p in preds[f"cpu@{t}"]} for t in THRESHOLDS}
            out[f"{tier}|{role}"] = {f: {str(t): greedy_tp(by[t][f], *infos[f], boxes_iou3d_gpu) for t in THRESHOLDS}
                                     for f in frames}
            tot = {t: sum(v[str(t)] for v in out[f"{tier}|{role}"].values()) for t in THRESHOLDS}
            print(tier, role, len(frames), tot, flush=True)
            # self-check: a higher threshold keeps a subset of detections, so TP cannot grow
            assert all(v["0.3"] >= v["0.5"] >= v["0.7"] for v in out[f"{tier}|{role}"].values())
    (HERE / "frame_tp.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
