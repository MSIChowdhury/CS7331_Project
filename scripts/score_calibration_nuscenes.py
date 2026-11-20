"""Native accuracy of each setting on a nuScenes calibration split (calibrate_controller.py --role calibration saved
predictions.pkl and marked accuracy_pending). Writes run.json["accuracy"][setting] = {"map_moderate": mAP x 100,
"nds": NDS x 100} so src/autotuner/env.Quality reads nuScenes mAP points like KITTI AP points; GT restricted to the
calibration samples (scripts/score_transfer_accuracy.nuscenes_scorer). Needs --gpus all (devkit/numba).
  python -m scripts.score_calibration_nuscenes RUN_DIR...
"""
import json
import pickle
import sys
from pathlib import Path
from scripts.score_transfer_accuracy import nuscenes_scorer, openpcdet_config
from src.pipeline.configurations import CONFIGURATIONS

INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")

for run in map(Path, sys.argv[1:]):
    record = json.loads((run / "run.json").read_text())
    if record.get("role") != "calibration" or record.get("accuracy_pending") != "nuscenes":
        raise ValueError(f"{run}: not a nuScenes calibration run awaiting scoring")
    spec = next(s for s in CONFIGURATIONS if s["id"] == record["configuration"])
    entry = next(e for e in json.loads(INVENTORY.read_text())["configs"] if e["id"] == record["configuration"])
    score = nuscenes_scorer(openpcdet_config(spec), record["frames"],
                            entry["precision"][record["backbone_precision"]]["data_manifest"])
    predictions = pickle.load((run / "predictions.pkl").open("rb"))
    by_frame = {name: {p["frame_id"]: p for p in preds} for name, preds in predictions.items()}
    record["accuracy"] = {}
    for name in record["settings"]:
        metrics = score([by_frame[name][f] for f in record["frames"]])
        record["accuracy"][name] = {"map_moderate": metrics["map"], "nds": metrics["nds"],
                                    "metric": "nuScenes detection_cvpr_2019 mAP and NDS x 100, GT = calibration samples"}
    record.pop("accuracy_pending")
    record["accuracy_scored_by"] = "scripts/score_calibration_nuscenes.py"
    (run / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(run, {k: round(v["map_moderate"], 2) for k, v in record["accuracy"].items()}, flush=True)
