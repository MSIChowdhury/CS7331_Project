"""A0 gate (STATUS 2026-12-03): test mAP R40 (moderate, 3 classes) of static thresholds cpu@{0.3,0.5,0.7} per tier on the
500 PP KITTI controller_test frames, against the summed TP of frame_tp.json. GPU container (KITTI eval).
  python experiments/phase_c/2026-12-03-accuracy-reward/a0_map.py   -> a0_map.json"""
import json
import os
from pathlib import Path
import pickle
import statistics

HERE = Path(__file__).parent
TRACES = Path("experiments/phase_c/2026-11-21-f3-controller-inputs/traces")


def main():
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    previous = Path.cwd(); os.chdir("/opt/OpenPCDet/tools")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg); os.chdir(previous)
    tp = json.loads((HERE / "frame_tp.json").read_text())
    out, ds = {}, None
    for tier in ("fp16", "bf16", "fp8", "int8", "fp4"):
        preds = pickle.load((TRACES / f"{tier}-controller_test" / "predictions.pkl").open("rb"))
        frames = [p["frame_id"] for p in preds["cpu@0.5"]]
        if ds is None:
            ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
            ds.kitti_infos = ds.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=frames)
        out[tier] = {}
        for t in ("0.3", "0.5", "0.7"):
            by = {p["frame_id"]: p for p in preds[f"cpu@{t}"]}
            _, m = ds.evaluation([by[f] for f in frames], cfg.CLASS_NAMES)
            out[tier][t] = {"map": statistics.mean(float(m[f"{c}_3d/moderate_R40"]) for c in cfg.CLASS_NAMES),
                            "tp": sum(v[t] for v in tp[f"{tier}|test"].values())}
        rank = lambda key: sorted(out[tier], key=lambda t: -out[tier][t][key])
        out[tier]["same_order"] = rank("map") == rank("tp")
        print(tier, out[tier], flush=True)
    out["A0_holds"] = sum(not out[t]["same_order"] for t in out) < 2
    (HERE / "a0_map.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
