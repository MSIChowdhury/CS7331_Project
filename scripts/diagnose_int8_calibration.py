"""Bounded training-only INT8 calibration diagnosis; no study observations.

Claim: an existing alternative calibration recipe reduces mean backbone feature
drift versus frozen entropy calibration on 32 disjoint training frames.
Methods are NVIDIA min/max and explicit Q/DQ with per-tensor absmax activations
and per-channel weights. Feature drift is a diagnostic, not detection accuracy.
Neither method adds a study configuration, algorithm, or publication figure.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import shutil
import time
import traceback

import numpy as np
import tensorrt as trt
import torch

from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.int8_calibration import MinMaxCalibrator, read_calibration_scales, export_explicit_int8
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.stage_harness import validate_predictions
from src.pipeline.study_engines import verified_study_engine
from src.pipeline.tensorrt_backbone import TensorRTBackbone


SOURCE = "https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html"


def diagnostic_ids(manifest, count=32):
    roles = manifest["roles"]
    calibration = roles["calibration"]
    heldout = set().union(*(set(roles.get(role, [])) for role in
                            ("full_validation", "controller_validation", "controller_test")))
    train = set(roles["controller_train"])
    if len(calibration) != 100 or len(set(calibration)) != 100 or not set(calibration) <= train or train & heldout:
        raise ValueError("Calibration/training roles must be disjoint from held-out roles")
    eligible = sorted(train - set(calibration), key=lambda x: (hashlib.sha256(("bmq-int8-diagnosis:" + x).encode()).hexdigest(), x))
    if len(eligible) < count:
        raise ValueError("Insufficient disjoint training diagnostic frames")
    return eligible[:count]


def compile_candidate(onnx_path, paths, output, method):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if method == "explicit_absmax" else 0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if method == "minmax":
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if method == "minmax":
        calibrator = MinMaxCalibrator(paths, output / "calibration.cache")
        config.int8_calibrator = calibrator
    serialized = builder.build_serialized_network(network, config)
    if serialized is None or (method == "minmax" and calibrator.batches != 100):
        raise ValueError("INT8 build must consume all 100 frozen training tensors")
    path = output / "cache" / "backbone_int8.engine"
    path.write_bytes(bytes(serialized))
    adapter = TensorRTBackbone(path)
    details = json.loads(adapter.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    inspector = output / "layers_int8.json"
    inspector.write_text(json.dumps(details, indent=2) + "\n")
    return adapter, path, inspector, convolution_coverage(details, "int8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kitti", "nuscenes"), required=True)
    parser.add_argument("--method", choices=("minmax", "explicit_absmax"), default="minmax")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    tier = args.output / args.method / "int8"
    (tier / "cache").mkdir(parents=True)
    started = time.monotonic()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "pipeline": "pointpillars", "dataset": args.dataset, "study_results": False,
              "latency": "not benchmarked", "accuracy": "not evaluated", "source": SOURCE,
              "claim": args.method + " calibration reduces training backbone feature drift versus frozen entropy calibration",
              "candidate_method": args.method,
              "selection_rule": "Lowest mean relative L2 versus original FP32 backbone over 32 disjoint training frames; tie retains entropy; require at least original native coverage",
              "validation_feedback_used": False, "frames": [], "calibration_inputs": [],
              "implementation_sha256": {str(p): sha256(p) for p in
                  (Path(__file__), Path("src/pipeline/int8_calibration.py"), Path("src/pipeline/nuscenes.py"))}}
    def save():
        (args.output / "diagnosis.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    try:
        spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_" + args.dataset)
        manifest_path = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json" if args.dataset == "kitti"
                             else "experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json")
        manifest = json.loads(manifest_path.read_text())
        ids = manifest["roles"]["calibration"]
        train_ids = diagnostic_ids(manifest)
        source = Path("experiments/phase_a_setup/2026-10-04-pp-" + args.dataset + "-native-calibrated")
        engines = {}
        baseline_evidence = {}
        for precision in ("fp16", "int8"):
            path = source / precision / "precision.json"
            engine_path, evidence = verified_study_engine(path, spec, manifest_path, precision)
            engines["fp16" if precision == "fp16" else "entropy"] = TensorRTBackbone(engine_path)
            baseline_evidence[precision] = {"path": str(path), "sha256": sha256(path), "engine_sha256": sha256(engine_path)}
        record.update(manifest_sha256=sha256(manifest_path), diagnostic_frame_ids=train_ids,
                      frame_role="controller_train, disjoint from calibration and all held-out roles",
                      original_engines=baseline_evidence, gpu=torch.cuda.get_device_name(), tensorrt=trt.__version__,
                      script_sha256=sha256(Path(__file__)))
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if args.dataset == "kitti":
            required = {p for frame in ids + train_ids for p in frame_paths(frame)}
            files = [p for p in manifest["files"] if p["path"] in required]
            integrity = verify_files(Path("data/kitti"), files)
            if len(files) != 4 * len(ids + train_ids) or integrity["status"] != "passed":
                raise ValueError("Training input integrity failed")
            pipeline = PointPillarsPilot(Path("data/kitti").resolve(), (Path("weights") / spec["checkpoint"]).resolve())
            load = pipeline.load_frame
        else:
            integrity = verify_files(Path(manifest["root"]), manifest["files"] + manifest["tables"])
            if integrity["status"] != "passed":
                raise ValueError("nuScenes input integrity failed")
            pipeline = PointPillarsNuScenes(manifest_path, "fp32")
            load = pipeline.load_training_frame
        record["input_integrity"] = integrity
        paths = []
        ranges = {}
        handles = []
        def observe(name):
            def hook(module, inputs):
                ranges[name] = max(ranges.get(name, 0.), float(inputs[0].abs().max()))
            return hook
        for name, module in pipeline.model.backbone_2d.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                handles.append(module.register_forward_pre_hook(observe(name)))
        with torch.inference_mode():
            for index, frame in enumerate(ids):
                if time.monotonic() - started > 3.8 * 3600:
                    raise TimeoutError("Stopped before four hours")
                batch = pipeline.pfn(pipeline.pillarize(load(frame)))
                values = batch["spatial_features"].float().contiguous().cpu().numpy()
                pipeline.model.backbone_2d(dict(batch))
                path = source / "cache" / ("calibration_" + frame + ".npy")
                if not np.array_equal(values, np.load(path, allow_pickle=False)):
                    raise ValueError("Cached calibration features differ from fresh inference: " + frame)
                paths.append(path)
                record["calibration_inputs"].append({"frame": frame, "sha256": sha256(path),
                    "shape": list(values.shape), "zero_fraction": float(np.count_nonzero(values == 0) / values.size),
                    "absmax": float(np.abs(values).max())})
                if (index + 1) % 25 == 0:
                    save()
                    print("Verified calibration", args.dataset, index + 1, flush=True)
            for handle in handles:
                handle.remove()
            model_path = source / "cache" / "backbone.onnx"
            if args.method == "explicit_absmax":
                copied = tier / "cache" / "backbone.onnx"
                shutil.copy2(model_path, copied)
                model_path = export_explicit_int8(copied, ranges)
            engines[args.method], engine_path, inspector, coverage = compile_candidate(model_path, paths, tier, args.method)
            if coverage["native_convolution_layers"] < evidence["coverage"]["native_convolution_layers"]:
                raise ValueError("Candidate reduced native coverage")
            precision = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "precision_setup",
                         "pipeline": "pointpillars", "dataset": args.dataset, "requested_precision": "int8",
                         "status": "passed", "backend": "tensorrt", "checkpoint_sha256": spec["checkpoint_sha256"],
                         "config_sha256": spec["config_sha256"], "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
                         "openpcdet_commit": OPENPCDET_COMMIT, "manifest_sha256": sha256(manifest_path),
                         "data_manifest": str(manifest_path), "gpu": torch.cuda.get_device_name(), "tensorrt": trt.__version__,
                         "latency": "not benchmarked", "accuracy": "not evaluated",
                         "calibration": {"ids": ids, "frame_role": "Frozen training calibration",
                                         "method": "Training-only TensorRT " + args.method + " calibration", "source": SOURCE,
                                         "cache_sha256": sha256(tier / "calibration.cache") if args.method == "minmax" else None,
                                         "activation_ranges": ranges if args.method == "explicit_absmax" else None,
                                         "weights": "Per-channel symmetric INT8" if args.method == "explicit_absmax" else "TensorRT implicit per-channel"},
                         "deconvolution_precision": "fp16", "coverage": coverage, "engine_sha256": sha256(engine_path),
                         "inspector_sha256": sha256(inspector), "onnx_sha256": sha256(model_path),
                         "checks": [], "claim": "Native INT8 weighted coverage; disclosed FP16 transposed-convolution fallback"}
            for frame in train_ids:
                batch = pipeline.pfn(pipeline.pillarize(load(frame)))
                reference = pipeline.model.backbone_2d(dict(batch))["spatial_features_2d"]
                row = {"frame": frame, "engines": {}}
                for method, engine in engines.items():
                    output = engine(batch["spatial_features"])
                    if output.shape != reference.shape or not torch.isfinite(output).all():
                        raise ValueError("Invalid native features")
                    relative = float((output - reference).norm() / reference.norm().clamp_min(1e-12))
                    predictions = pipeline.head_nms({**batch, "spatial_features_2d": output})
                    validate_predictions(predictions, len(pipeline.config.CLASS_NAMES), 9 if args.dataset == "nuscenes" else 7)
                    row["engines"][method] = {"relative_l2_vs_fp32": relative, "detections": len(predictions[0]["pred_scores"]),
                                              "finite": True, "finite_predictions": True}
                    if method == args.method:
                        precision["checks"].append({"frame": frame, "relative_l2_vs_pytorch_fp32": relative,
                                                     "finite": True, "finite_predictions": True})
                record["frames"].append(row)
                save()
            precision["execution"] = {"finite": True, "finite_predictions": True}
            (tier / "precision.json").write_text(json.dumps(precision, indent=2) + "\n")
            verified_study_engine(tier / "precision.json", spec, manifest_path, "int8")
        means = {method: statistics.mean(row["engines"][method]["relative_l2_vs_fp32"] for row in record["frames"])
                 for method in engines}
        selected = args.method if means[args.method] < means["entropy"] else "entropy"
        record.update(status="passed", mean_relative_l2=means, selected_method=selected,
                      selected_engine_evidence=str(tier / "precision.json" if selected == args.method else source / "int8" / "precision.json"),
                      selected_engine_evidence_sha256=sha256(tier / "precision.json" if selected == args.method else source / "int8" / "precision.json"),
                      candidate_calibration_scales=read_calibration_scales(tier / "calibration.cache") if args.method == "minmax" else ranges,
                      original_accuracy_results_preserved=True, finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        (args.output / "error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k: record.get(k) for k in ("status", "dataset", "mean_relative_l2", "selected_method", "error")}), flush=True)
    return 0 if record["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
