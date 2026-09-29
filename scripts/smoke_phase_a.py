"""Single-frame setup smoke; deliberately no latency/accuracy claims."""
import argparse
from pathlib import Path
import json
import torch
from src.pipeline.pointpillars import PointPillarsPilot

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    args = parser.parse_args()
    torch.manual_seed(7331)
    torch.set_num_threads(1)
    pilot = PointPillarsPilot(args.root.resolve(), Path("weights/pointpillar.pth").resolve())
    frame = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())["evaluation_ids"][0]
    with torch.inference_mode():
        pred = pilot.run(pilot.load_frame(frame))[0]
    torch.cuda.synchronize()
    assert all(torch.isfinite(pred[k]).all() for k in ("pred_boxes", "pred_scores"))
    assert pred["pred_boxes"].shape[0] == pred["pred_scores"].shape[0] == pred["pred_labels"].shape[0]
    assert pred["pred_boxes"].shape[0] > 0
    print(json.dumps({"pipeline": "pointpillars", "dataset": "kitti", "frame": frame,
                      "precision": "native FP32", "detections": len(pred["pred_scores"]), "status": "passed"}))
