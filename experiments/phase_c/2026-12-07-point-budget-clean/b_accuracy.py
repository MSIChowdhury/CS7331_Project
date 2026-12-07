"""B (STATUS 2026-12-03, pre-registered): accuracy side of the point-budget traces. GPU container (3D IoU, KITTI eval).
  python experiments/phase_c/2026-12-07-point-budget-clean/b_accuracy.py tp        -> frame_tp.json, b0_map.json
  python experiments/phase_c/2026-12-07-point-budget-clean/b_accuracy.py policies  -> policy_map.json (after b_eval.py)
TP per frame and budget as in A (frame_tp.py, same matching). B0: test mAP R40 (moderate, 3 classes) per tier and
static budget. policies: test mAP of every learned policy run in b_settings.json, mean over seeds."""
import importlib.util
import json
import os
from pathlib import Path
import pickle
import statistics
import sys

HERE = Path(__file__).parent
TIERS, ROLES, BUDGETS = ("fp16", "int8", "fp4"), ("train", "validation", "test"), ("1.0", "0.75", "0.5", "0.25")
spec = importlib.util.spec_from_file_location("frame_tp", HERE.parent / "2026-12-03-accuracy-reward" / "frame_tp.py")
ftp = importlib.util.module_from_spec(spec); spec.loader.exec_module(ftp)


def preds(tier, role):
    return pickle.load((HERE / "traces" / f"{tier}-controller_{role}" / "predictions.pkl").open("rb"))


def main(mode):
    import numpy as np
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    previous = Path.cwd(); os.chdir("/opt/OpenPCDet/tools")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg); os.chdir(previous)
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
    test_frames = [p["frame_id"] for p in preds("fp16", "test")["1.0"]]
    ds.kitti_infos = ds.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=test_frames)

    def mAP(pred_list):
        _, m = ds.evaluation(pred_list, cfg.CLASS_NAMES)
        return statistics.mean(float(m[f"{c}_3d/moderate_R40"]) for c in cfg.CLASS_NAMES)

    if mode == "tp":
        from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
        gt, out, b0 = {}, {}, {}
        for tier in TIERS:
            for role in ROLES:
                p = preds(tier, role)
                frames = [x["frame_id"] for x in p["1.0"]]
                missing = [f for f in frames if f not in gt]
                if missing:
                    for info in ds.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=missing):
                        a = info["annos"]; n = int((a["name"] != "DontCare").sum())
                        keep = np.array([x in ftp.IOU for x in a["name"][:n]]) & (a["difficulty"][:n] >= 0) & (a["difficulty"][:n] <= 1)
                        gt[info["point_cloud"]["lidar_idx"]] = (a["gt_boxes_lidar"][keep], a["name"][:n][keep])
                by = {b: {x["frame_id"]: x for x in p[b]} for b in BUDGETS}
                out[f"{tier}|{role}"] = {f: {b: ftp.greedy_tp(by[b][f], *gt[f], boxes_iou3d_gpu) for b in BUDGETS}
                                         for f in frames}
                if role == "test":
                    b0[tier] = {b: {"map": mAP([by[b][f] for f in test_frames]),
                                    "tp": sum(v[b] for v in out[f"{tier}|test"].values())} for b in BUDGETS}
                    print(tier, b0[tier], flush=True)
        (HERE / "frame_tp.json").write_text(json.dumps(out) + "\n")
        (HERE / "b0_map.json").write_text(json.dumps(b0, indent=1) + "\n")
    else:
        suffix = sys.argv[2] if len(sys.argv) > 2 else ""  # "_explore" for the exploratory lambdas
        settings = json.loads((HERE / f"b_settings{suffix}.json").read_text())
        by = {t: {b: {x["frame_id"]: x for x in preds(t, "test")[b]} for b in BUDGETS} for t in TIERS}
        groups = {}
        for key, chosen in settings.items():  # kind|lambda|tier|seed
            kind, lam, tier, _ = key.split("|")
            groups.setdefault(f"{kind}|{lam}|{tier}", []).append(mAP([by[tier][chosen[f]][f] for f in test_frames]))
        out = {k: {"map_mean": statistics.mean(v), "map_by_seed": v} for k, v in groups.items()}
        for k, v in out.items():
            print(k, round(v["map_mean"], 2), flush=True)
        (HERE / f"policy_map{suffix}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
