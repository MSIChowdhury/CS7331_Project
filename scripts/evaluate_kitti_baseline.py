"""Phase A full-validation PointPillars/KITTI accuracy using OpenPCDet's native evaluator."""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import re
import shutil
import traceback

import numpy as np
import torch

from src.data.kitti_manifest import availability, frame_paths, sha256, verify_files, SPLIT_HASHES
from src.pipeline.configurations import CONFIGURATIONS, check_artifact
from src.pipeline.pilot_results import ResultRow
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def strict_r11_3d(text, class_name):
    threshold = "0.70" if class_name == "Car" else "0.50"
    header = f"{class_name} AP@{threshold}, {threshold}, {threshold}:"
    block = text.split(header, 1)
    if len(block) != 2:
        raise ValueError("Missing strict AP_R11 block for " + class_name)
    match = re.search(r"^3d\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)", block[1], re.MULTILINE)
    if not match:
        raise ValueError("Missing native AP_R11 result")
    return dict(zip(("easy", "moderate", "hard"), map(float, match.groups())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-precision", choices=("fp32", "fp16", "bf16", "fp8", "int8"), default="fp16")
    parser.add_argument("--reuse-inference", type=Path, help="Trusted local prior run; verify provenance and cached frame identities")
    parser.add_argument("--engine-evidence", type=Path, help="Verified frozen-training study engine; no pilot substitution")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    official = Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt")
    ids = official.read_text().split()
    if sha256(official) != SPLIT_HASHES["val"] or set(ids) != set(manifest["roles"]["full_validation"]):
        raise ValueError("Full official validation membership/provenance mismatch")
    required = {p for frame in ids for p in frame_paths(frame)}
    records = [item for item in manifest["files"] if item["path"] in required]
    if {item["path"] for item in records} != required or verify_files(args.root, records)["status"] != "passed":
        raise ValueError("Full validation inputs lack verified manifest coverage")
    if not availability(args.root, ids)["complete"]:
        raise ValueError("Full validation data incomplete")
    spec = CONFIGURATIONS[0]
    for path, expected in ((Path("weights/pointpillar.pth"), spec["checkpoint_sha256"]),
                           (Path("/opt/OpenPCDet/tools/cfgs") / spec["config"], spec["config_sha256"])):
        if check_artifact(path, expected)["status"] != "passed":
            raise ValueError("Pinned model artifact changed")
    args.output.mkdir(parents=True)
    cache = args.output / "cache"
    cache.mkdir()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "phase_a_baseline_accuracy",
              "pipeline": "pointpillars", "dataset": "kitti", "backbone_precision": args.backbone_precision,
              "frames": len(ids), "manifest_sha256": sha256(args.manifest),
              "checkpoint_sha256": spec["checkpoint_sha256"], "config_sha256": spec["config_sha256"],
              "gpu": torch.cuda.get_device_name(), "status": "blocked",
              "scope": "Full native KITTI validation; PFN/head remain FP32, fixed default GPU NMS",
              "latency": "not benchmarked", "energy": "not measured"}
    import importlib.metadata
    record["environment"] = {name: importlib.metadata.version(name)
                             for name in ("torch", "numba", "llvmlite", "cuda-python")}

    try:
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipeline = PointPillarsPilot(args.root.resolve(), Path("weights/pointpillar.pth").resolve())
        dataset = KittiDataset(pipeline.config.DATA_CONFIG, pipeline.config.CLASS_NAMES,
                               training=False, root_path=args.root.resolve())
        if args.engine_evidence:
            from src.pipeline.study_engines import verified_study_engine
            engine, evidence = verified_study_engine(args.engine_evidence, spec, args.manifest, args.backbone_precision)
            pipeline.engine = TensorRTBackbone(engine)
            record.update(engine_sha256=sha256(engine), engine_evidence=str(args.engine_evidence),
                          engine_evidence_sha256=sha256(args.engine_evidence),
                          native_weighted_coverage=evidence["coverage"],
                          calibration=evidence["calibration"], tf32=False)
        elif args.backbone_precision != "fp32":
            if args.backbone_precision not in ("fp16", "int8"):
                raise ValueError("Study engine evidence required for this precision")
            metadata = json.loads(Path("experiments/phase_0_pilot/run/metadata.json").read_text())
            engine = Path("experiments/phase_0_pilot/run/cache") / ("backbone_" + args.backbone_precision + ".engine")
            if check_artifact(engine, metadata["engine_sha256"][args.backbone_precision])["status"] != "passed":
                raise ValueError("Engine does not match recorded pilot hash")
            pipeline.engine = TensorRTBackbone(engine)
            record["engine_sha256"] = sha256(engine)
        if args.reuse_inference:
            prior = json.loads((args.reuse_inference / "accuracy.json").read_text())
            for key in ("pipeline", "dataset", "backbone_precision", "frames", "manifest_sha256",
                        "checkpoint_sha256", "config_sha256", "engine_sha256"):
                if prior.get(key) != record.get(key):
                    raise ValueError("Cached inference provenance mismatch: " + key)
            for filename, hash_key in (("validation_infos.pkl", "ground_truth_sha256"),
                                       ("predictions.pkl", "prediction_sha256")):
                source = args.reuse_inference / "cache" / filename
                if prior.get(hash_key) and sha256(source) != prior[hash_key]:
                    raise ValueError("Cached inference hash mismatch: " + filename)
            for filename in ("validation_infos.pkl", "predictions.pkl"):
                source = args.reuse_inference / "cache" / filename
                shutil.copy2(source, cache / filename)
            with (cache / "validation_infos.pkl").open("rb") as stream:
                dataset.kitti_infos = pickle.load(stream)
            with (cache / "predictions.pkl").open("rb") as stream:
                predictions = pickle.load(stream)
            if [x["point_cloud"]["lidar_idx"] for x in dataset.kitti_infos] != ids:
                raise ValueError("Cached ground-truth identities mismatch")
            if [str(x["frame_id"]) for x in predictions] != ids:
                raise ValueError("Cached prediction identities mismatch")
            if any(not np.isfinite(x[key]).all() for x in predictions
                   for key in ("location", "dimensions", "rotation_y", "score", "bbox")):
                raise ValueError("Nonfinite cached predictions")
            record["reused_inference"] = str(args.reuse_inference)
        else:
            # Ground truth stays outside the inference wrapper.
            with (args.output / "info_preparation.log").open("w") as stream, redirect_stdout(stream):
                dataset.kitti_infos = dataset.get_infos(num_workers=4, has_label=True,
                                                       count_inside_pts=False, sample_id_list=ids)
            with (cache / "validation_infos.pkl").open("wb") as stream:
                pickle.dump(dataset.kitti_infos, stream)
            predictions = []
            with torch.inference_mode():
                for index, frame in enumerate(ids):
                    raw = pipeline.load_frame(frame)
                    pred = pipeline.run(raw)
                    if not all(bool(torch.isfinite(pred[0][key]).all()) for key in ("pred_boxes", "pred_scores")):
                        raise ValueError("Nonfinite predictions at " + frame)
                    batch_meta = {"frame_id": [frame], "calib": [raw["calib"]],
                                  "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))}
                    predictions.extend(dataset.generate_prediction_dicts(batch_meta, pred, pipeline.config.CLASS_NAMES))
                    if (index + 1) % 250 == 0:
                        print(f"Accuracy inference: {index + 1}/{len(ids)}", flush=True)
            with (cache / "predictions.pkl").open("wb") as stream:
                pickle.dump(predictions, stream)
        record["prediction_sha256"] = sha256(cache / "predictions.pkl")
        record["ground_truth_sha256"] = sha256(cache / "validation_infos.pkl")
        record["evaluator"] = "pinned OpenPCDet native KITTI, unmodified evaluation/IoU code"
        text, metrics = dataset.evaluation(predictions, pipeline.config.CLASS_NAMES)
        (args.output / "native_evaluation.txt").write_text(text)
        record["ap_r40"] = {key: float(value) for key, value in metrics.items()}
        record["ap_r11_3d_strict"] = {name: strict_r11_3d(text, name) for name in pipeline.config.CLASS_NAMES}
        rows = []
        for name, values in record["ap_r11_3d_strict"].items():
            for difficulty, ap in values.items():
                rows.append(ResultRow("full_val", args.backbone_precision, "full", "accuracy",
                    None, None, None, 0, 0, experiment="phase_a_baseline", evaluation_mode="accuracy",
                    backend="tensorrt" if args.backbone_precision != "fp32" else "pytorch",
                    map_metric=ap, accuracy_metric="KITTI 3D AP_R11 strict IoU",
                    metric_class=name, metric_difficulty=difficulty).to_dict())
        for key, ap in record["ap_r40"].items():
            name, definition = key.split("/", 1)
            if not name.endswith("_3d") or name.removesuffix("_3d") not in pipeline.config.CLASS_NAMES:
                continue
            rows.append(ResultRow("full_val", args.backbone_precision, "full", "accuracy",
                None, None, None, 0, 0, experiment="phase_a_baseline", evaluation_mode="accuracy",
                backend="tensorrt" if args.backbone_precision != "fp32" else "pytorch",
                map_metric=ap, accuracy_metric="KITTI 3D AP_R40 strict IoU",
                metric_class=name.removesuffix("_3d"), metric_difficulty=definition.removesuffix("_R40")).to_dict())
        with (args.output / "results.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        record["results_sha256"] = sha256(args.output / "results.csv")
        record["status"] = "passed"
        record["prediction_sha256"] = sha256(cache / "predictions.pkl")
        print(text)
    except Exception as exc:
        record["error"] = str(exc)
        (args.output / "error.log").write_text(traceback.format_exc())
    (args.output / "accuracy.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: value for key, value in record.items()
                      if key not in ("ap_r40", "ap_r11_3d_strict")}, indent=2))
    if record["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
