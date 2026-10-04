"""Native full-validation accuracy for pinned DSVT and SECOND KITTI checkpoints."""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import torch

from scripts.evaluate_kitti_baseline import strict_r11_3d
from src.data.kitti_manifest import frame_paths, sha256, verify_files, SPLIT_HASHES
from src.pipeline.dsvt import DSVTKitti, TRAINING_RUN
from src.pipeline.second import SecondKitti
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES
from src.pipeline.pilot_results import ResultRow

def verify_validation(root, manifest, official):
    ids = official.read_text().split()
    train = Path("/opt/OpenPCDet/data/kitti/ImageSets/train.txt").read_text().split()
    if sha256(official) != SPLIT_HASHES["val"] or set(ids) != set(manifest["roles"]["full_validation"]):
        raise ValueError("Full official validation provenance mismatch")
    if len(ids) != 3769 or len(set(ids)) != len(ids) or set(ids) & set(train):
        raise ValueError("Validation split incomplete, duplicated or overlaps training")
    required = {path for frame in ids for path in frame_paths(frame)}
    records = [item for item in manifest["files"] if item["path"] in required]
    if len(records) != len(required) or {r["path"] for r in records} != required:
        raise ValueError("Validation manifest contains missing or duplicate inputs")
    result = verify_files(root, records)
    if result["status"] != "passed":
        raise ValueError("Validation inputs failed integrity verification: " + str(result))
    return ids, result

def main(pipeline_name="dsvt"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cache = args.output / "cache"; cache.mkdir()
    started = time.monotonic()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "phase_a_baseline_accuracy", "pipeline": pipeline_name, "dataset": "kitti",
              "backbone_precision": args.backbone_precision, "status": "running",
              "latency": "not benchmarked", "energy": "not measured", "phase_b_ready": False,
              "scope": "Pinned checkpoint, full official KITTI validation, native strict IoU AP",
              "precision_scope": "Both 3D and dense 2D backbones; VFE/head FP32",
              "environment": {name: importlib.metadata.version(name) for name in
                              ("torch", "numba", "llvmlite", "cuda-python", "nuscenes-devkit")}}
    def save():
        (args.output / "accuracy.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    try:
        manifest = json.loads(args.manifest.read_text())
        official = Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt")
        ids, integrity = verify_validation(args.root, manifest, official)
        torch.set_num_threads(1); torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipeline = (DSVTKitti if pipeline_name == "dsvt" else SecondKitti)(args.root.resolve(), args.backbone_precision)
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        dataset = KittiDataset(pipeline.config.DATA_CONFIG, pipeline.config.CLASS_NAMES,
                               training=False, root_path=args.root.resolve())
        spec = next(s for s in CONFIGURATIONS if s["pipeline"] == pipeline_name and s["dataset"] == "kitti")
        record.update(frames=len(ids), manifest_sha256=sha256(args.manifest),
            checkpoint_sha256=pipeline.report["checkpoint_sha256"],
            config_sha256=spec["config_sha256"],
            dataset_config_sha256=spec.get("dataset_config_sha256", DATASET_CONFIG_HASHES[spec["dataset_config"]]),
            openpcdet_commit=manifest["openpcdet_commit"], input_integrity=integrity,
            official_validation_split_sha256=sha256(official),
            gpu=torch.cuda.get_device_name(), tf32=False, completed_inference_frames=0,
            checkpoint_selection="Pinned checkpoint, no validation-based selection or hyperparameter tuning")
        if pipeline_name == "dsvt":
            record.update(resolved_config_sha256=sha256(TRAINING_RUN / "training_config.yaml"),
                          training_completion_sha256=sha256(TRAINING_RUN / "completion_review.json"),
                          checkpoint_selection="Fixed epoch 80, no validation-based selection or hyperparameter tuning",
                          training_limitation="Microbatch 2 with accumulation 2 changes source batch-4 BatchNorm statistics",
                          precision_scope="Transformer 3D and dense 2D backbones; VFE/head FP32; FP32 geometric position construction")
        else:
            record.update(training="none; published pretrained checkpoint",
                          conversion="Upstream spconv checkpoint layout conversion, complete strict coverage")
        save()
        with (args.output / "info_preparation.log").open("w") as stream, redirect_stdout(stream):
            dataset.kitti_infos = dataset.get_infos(num_workers=8, has_label=True,
                                                    count_inside_pts=False, sample_id_list=ids)
        with (cache / "validation_infos.pkl").open("wb") as stream:
            pickle.dump(dataset.kitti_infos, stream)
        predictions = []
        with torch.inference_mode():
            for index, frame in enumerate(ids):
                raw = pipeline.load_frame(frame)
                pred = pipeline.run(raw)
                value = pred[0]
                for key in ("pred_boxes", "pred_scores"):
                    if not bool(torch.isfinite(value[key]).all()):
                        raise ValueError("Nonfinite predictions at " + frame)
                n = len(value["pred_scores"])
                if value["pred_boxes"].shape != (n, 7) or len(value["pred_labels"]) != n:
                    raise ValueError("Prediction shape mismatch at " + frame)
                if not bool(((value["pred_labels"] >= 1) &
                            (value["pred_labels"] <= len(pipeline.config.CLASS_NAMES))).all()):
                    raise ValueError("Invalid prediction classes at " + frame)
                meta = {"frame_id": [frame], "calib": [raw["calib"]],
                        "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))}
                predictions.extend(dataset.generate_prediction_dicts(meta, pred, pipeline.config.CLASS_NAMES))
                if index == 0 or (index + 1) % 250 == 0 or index + 1 == len(ids):
                    record.update(completed_inference_frames=index + 1, backbone_execution=pipeline.execution)
                    save()
                    print(json.dumps({"inference_frames": index + 1, "total": len(ids),
                                      "precision": args.backbone_precision, "detections": n}), flush=True)
        if [str(x["frame_id"]) for x in predictions] != ids:
            raise ValueError("Prediction frame ordering/membership mismatch")
        if any(not np.isfinite(x[key]).all() for x in predictions
               for key in ("location", "dimensions", "rotation_y", "score", "bbox")):
            raise ValueError("Nonfinite converted predictions")
        with (cache / "predictions.pkl").open("wb") as stream:
            pickle.dump(predictions, stream)
        record.update(prediction_sha256=sha256(cache / "predictions.pkl"),
                      ground_truth_sha256=sha256(cache / "validation_infos.pkl"),
                      status="evaluating", evaluator="Pinned OpenPCDet native KITTI, unchanged IoU/AP code")
        save()
        text, metrics = dataset.evaluation(predictions, pipeline.config.CLASS_NAMES)
        (args.output / "native_evaluation.txt").write_text(text)
        record["ap_r40"] = {key: float(value) for key, value in metrics.items()}
        record["ap_r11_3d_strict"] = {name: strict_r11_3d(text, name) for name in pipeline.config.CLASS_NAMES}
        rows = []
        for name, values in record["ap_r11_3d_strict"].items():
            for difficulty, ap in values.items():
                rows.append(ResultRow("full_val", args.backbone_precision, "full", "accuracy",
                    None, None, None, 0, 0, experiment="phase_a_baseline", evaluation_mode="accuracy",
                    pipeline=pipeline_name, dataset="kitti", backend="pytorch/spconv" if pipeline_name == "second" else "pytorch", map_metric=ap,
                    accuracy_metric="KITTI 3D AP_R11 strict IoU", metric_class=name,
                    metric_difficulty=difficulty).to_dict())
        for key, ap in record["ap_r40"].items():
            name, definition = key.split("/", 1)
            if not name.endswith("_3d") or name.removesuffix("_3d") not in pipeline.config.CLASS_NAMES:
                continue
            rows.append(ResultRow("full_val", args.backbone_precision, "full", "accuracy",
                None, None, None, 0, 0, experiment="phase_a_baseline", evaluation_mode="accuracy",
                pipeline=pipeline_name, dataset="kitti", backend="pytorch/spconv" if pipeline_name == "second" else "pytorch", map_metric=ap,
                accuracy_metric="KITTI 3D AP_R40 strict IoU", metric_class=name.removesuffix("_3d"),
                metric_difficulty=definition.removesuffix("_R40")).to_dict())
        with (args.output / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        record.update(status="passed", results_sha256=sha256(args.output / "results.csv"),
                      elapsed_seconds=time.monotonic() - started, finished_utc=datetime.now(timezone.utc).isoformat())
        print(text, flush=True)
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        (args.output / "error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record["status"] == "passed" else 2

if __name__ == "__main__":
    raise SystemExit(main())
