"""Bounded training-only SECOND INT8 integration; no AP or latency claims.

All 12 sparse operators use native INT8, including zero-padded early layers.
The dense backbone is exported and built as matched TRT FP16/INT8 engines.
Inspector coverage is reported rather than assuming every layer obeyed INT8.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from scripts.prepare_native_pointpillars import compile_engine
from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.blackwell_runtime import nvrtc_identity
from src.pipeline.second import SecondKitti
from src.pipeline.padded_sparse_int8 import PaddedSparseInt8, SparseInt8ReferenceAudit
from src.pipeline.sparse_int8 import aligned_features
from src.pipeline.stage_harness import validate_predictions
from src.pipeline.tensorrt_backbone import BackboneExport


def install(backbone, name, module):
    parent, child = name.rsplit(".", 1)
    backbone.get_submodule(parent)._modules[child] = module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cache = args.output / "cache"
    cache.mkdir()
    started = time.monotonic()
    deadline = started + 3.8 * 3600
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "pipeline": "second", "dataset": "kitti",
        "study_results": False, "phase_b_ready": False,
        "native_backbone_precision_verified": False, "accuracy": "not evaluated",
        "latency": "not benchmarked", "frames": [], "dense_engines": {},
        "scope": "12 native sparse INT8 operators plus inspected dense TensorRT engines",
        "source": "https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md"}
    def save():
        (args.output / "integration.json").write_text(json.dumps(record, indent=2) + "\n")
    def bounded():
        if time.monotonic() >= deadline:
            raise TimeoutError("Stopped before four hours")
    save()
    try:
        from spconv.pytorch.conv import SparseConvolution
        record["compiler"] = nvrtc_identity()
        record["implementation_sha256"] = {str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/padded_sparse_int8.py"),
            Path("src/pipeline/second.py"), Path("src/pipeline/sparse_int8.py"),
            Path("src/pipeline/blackwell_runtime.py"), Path("src/pipeline/tensorrt_backbone.py"),
            Path("scripts/prepare_native_pointpillars.py"), Path("scripts/check_backbone_precision.py"))}
        manifest_path = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
        manifest = json.loads(manifest_path.read_text())
        ids = manifest["roles"]["calibration"]
        heldout = set().union(*(set(manifest["roles"].get(r, [])) for r in
                                ("full_validation", "controller_validation", "controller_test")))
        if len(ids) != 100 or len(set(ids)) != 100 or not set(ids) <= set(manifest["roles"]["controller_train"]) or set(ids) & heldout:
            raise ValueError("Frozen training-only calibration required")
        required = {p for frame in ids for p in frame_paths(frame)}
        files = [p for p in manifest["files"] if p["path"] in required]
        integrity = verify_files(Path("data/kitti"), files)
        if len(files) != 400 or integrity["status"] != "passed":
            raise ValueError("Training input integrity failed")
        record["input_integrity"] = integrity
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        wrapper = SecondKitti(Path("data/kitti").resolve(), "fp32")
        record.update(manifest_sha256=sha256(manifest_path), checkpoint_sha256=sha256(wrapper.checkpoint),
                      gpu=torch.cuda.get_device_name(), calibration_ids=ids)
        layers = {n: m for n, m in wrapper.model.backbone_3d.named_modules() if isinstance(m, SparseConvolution)}
        if len(layers) != 12:
            raise ValueError("Pinned SECOND sparse topology changed")
        ranges = {n: {"input_absmax": 0., "output_absmax": 0.} for n in layers}
        handles = []
        def capture(name):
            def hook(module, inputs, output):
                for field, value in (("input_absmax", inputs[0].features),
                                     ("output_absmax", output.features)):
                    maximum = float(value.abs().max())
                    if not np.isfinite(maximum):
                        raise ValueError("Nonfinite calibration feature")
                    ranges[name][field] = max(ranges[name][field], maximum)
            return hook
        for name, layer in layers.items():
            handles.append(layer.register_forward_hook(capture(name)))
        with torch.inference_mode():
            try:
                for i, frame in enumerate(ids):
                    bounded()
                    wrapper.run(wrapper.load_frame(frame))
                    if (i + 1) % 25 == 0:
                        print("Calibrated original SECOND", i + 1, flush=True)
            finally:
                for handle in handles:
                    handle.remove()
            references = {}
            for frame in ids[:3]:
                batch = wrapper.pfn(wrapper.pillarize(wrapper.load_frame(frame)))
                tensor = wrapper.model.backbone_3d(batch)["encoded_spconv_tensor"]
                references[frame] = (tensor.indices.clone(), tensor.features.clone())
            audits = {}
            adapters = {}
            for name, layer in layers.items():
                values = ranges[name]
                adapter = PaddedSparseInt8(layer, max(values["input_absmax"] / 127, 1e-8),
                    max(values["output_absmax"] / 127, 1e-8), name).eval()
                audit = SparseInt8ReferenceAudit(adapter, layer).eval()
                install(wrapper.model.backbone_3d, name, audit)
                adapters[name], audits[name] = adapter, audit
            record.update(calibration_ranges=ranges, calibration_recipe="Original FP32 sparse absmax on frozen 100 training frames",
                          native_sparse_layers=list(layers), sparse_fallback_layers=[])
            for frame in ids[:3]:
                bounded()
                raw = wrapper.load_frame(frame)
                batch = wrapper.pfn(wrapper.pillarize(raw))
                tensor = wrapper.model.backbone_3d(batch)["encoded_spconv_tensor"]
                output = tensor.features
                indices, values = references[frame]
                reference = aligned_features(indices, values, tensor.indices, tensor.spatial_shape, tensor.batch_size)
                batch = wrapper.model.backbone_2d(wrapper.model.map_to_bev_module(batch))
                predictions = wrapper.head_nms(batch)
                validate_predictions(predictions, len(wrapper.config.CLASS_NAMES))
                record["frames"].append({"frame": frame, "status": "passed", "finite_predictions": True,
                    "detections": len(predictions[0]["pred_scores"]),
                    "sparse_relative_l2_vs_fp32": float((output-reference).norm()/reference.norm()),
                    "layers": {n: audit.checks[-1] for n, audit in audits.items()}})
                save()
            # Entire diagnostic wrappers and original validation hooks are removed.
            for name, adapter in adapters.items():
                install(wrapper.model.backbone_3d, name, adapter)
            for handle in wrapper.validation_hooks:
                handle.remove()
            record["auditor_removed"] = not any(isinstance(m, SparseInt8ReferenceAudit)
                                                for m in wrapper.model.modules())
            record["validation_hooks_removed"] = True
            record["production_repeat_checks"] = []
            for frame in ids[:3]:
                raw = wrapper.load_frame(frame)
                first = wrapper.run(raw)
                second = wrapper.run(raw)
                for a, b in zip(first, second):
                    for key in ("pred_boxes", "pred_scores", "pred_labels"):
                        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                validate_predictions(first, len(wrapper.config.CLASS_NAMES))
                record["production_repeat_checks"].append({"frame": frame, "bitwise_predictions_match": True})
            # Dense INT8 calibration sees the deployed quantized sparse producer.
            # Save exactly one input for each frozen training identity.
            paths = []
            for i, frame in enumerate(ids):
                bounded()
                batch = wrapper.pfn(wrapper.pillarize(wrapper.load_frame(frame)))
                batch = wrapper.model.map_to_bev_module(wrapper.model.backbone_3d(batch))
                sample = batch["spatial_features"].float().contiguous()
                if not bool(sample.isfinite().all()):
                    raise ValueError("Nonfinite deployed dense calibration input")
                path = cache / ("calibration_" + frame + ".npy")
                np.save(path, sample.cpu().numpy())
                paths.append(path)
                if (i + 1) % 25 == 0:
                    print("Calibrated deployed SECOND dense", i + 1, flush=True)
            record["dense_calibration"] = {"ids": ids, "upstream": "All 12 native sparse INT8",
                "method": "TensorRT entropy, training-only", "input_sha256": {p.name:sha256(p) for p in paths}}
            onnx_path = cache / "backbone.onnx"
            torch.onnx.export(BackboneExport(wrapper.model.backbone_2d).eval(), sample, str(onnx_path),
                input_names=["spatial_features"], output_names=["spatial_features_2d"], opset_version=17, dynamo=False)
            bounded()
            fp32, _, _ = compile_engine(onnx_path, "fp32_check", paths, cache)
            reference = wrapper.model.backbone_2d(dict(batch))["spatial_features_2d"]
            torch.testing.assert_close(fp32(sample), reference, rtol=2e-4, atol=2e-4)
            record["dense_fp32_export_check"] = "passed"
            del fp32
            engines = {}
            for precision in ("fp16", "int8"):
                bounded()
                tier = args.output / precision
                tier.mkdir()
                tier_cache = tier / "cache"
                tier_cache.mkdir()
                print("Building matched dense engine", precision, flush=True)
                engine, details, engine_path = compile_engine(onnx_path, precision, paths, tier_cache)
                inspector_path = tier / "layers.json"
                inspector_path.write_text(json.dumps(details, indent=2) + "\n")
                record["dense_engines"][precision] = {"status": "passed",
                    "engine_path": str(engine_path), "engine_sha256": sha256(engine_path),
                    "inspector_sha256": sha256(inspector_path), "onnx_sha256": sha256(onnx_path),
                    "coverage": convolution_coverage(details, precision), "checks": []}
                engines[precision] = engine
                for frame in ids[:3]:
                    batch = wrapper.pfn(wrapper.pillarize(wrapper.load_frame(frame)))
                    batch = wrapper.model.map_to_bev_module(wrapper.model.backbone_3d(batch))
                    original = wrapper.model.backbone_2d(dict(batch))["spatial_features_2d"]
                    output = engine(batch["spatial_features"])
                    if output.shape != original.shape or not bool(output.isfinite().all()):
                        raise ValueError("Invalid dense engine output")
                    predictions = wrapper.head_nms({**batch, "spatial_features_2d": output})
                    validate_predictions(predictions, len(wrapper.config.CLASS_NAMES))
                    record["dense_engines"][precision]["checks"].append({"frame": frame,
                        "finite_predictions": True, "detections": len(predictions[0]["pred_scores"]),
                        "dense_relative_l2_vs_fp32_same_sparse_input": float((output-original).norm()/original.norm())})
                save()
            # Actual complete matched FP16 pipeline needs an FP16 sparse producer.
            baseline = SecondKitti(Path("data/kitti").resolve(), "fp16")
            for handle in baseline.validation_hooks:
                handle.remove()
            record["matched_fp16_pipeline_checks"] = []
            for frame in ids[:3]:
                bounded()
                batch = baseline.pfn(baseline.pillarize(baseline.load_frame(frame)))
                batch = baseline.model.map_to_bev_module(baseline.model.backbone_3d(batch))
                batch["spatial_features_2d"] = engines["fp16"](batch["spatial_features"].float())
                predictions = baseline.head_nms(batch)
                validate_predictions(predictions, len(baseline.config.CLASS_NAMES))
                record["matched_fp16_pipeline_checks"].append({"frame": frame, "finite_predictions": True,
                    "detections": len(predictions[0]["pred_scores"])})
            record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.monotonic()-started, native_sparse_layer_count=len(adapters),
                total_sparse_layer_count=len(layers),
                outstanding=["Inspect dense fallback policy", "Native instruction and accumulator proof",
                             "Full validation AP for both matched pipelines", "Reviewed full-grid precision contract"])
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)},
                      elapsed_seconds=time.monotonic()-started)
        (args.output / "error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status", "native_sparse_layer_count", "error")}), flush=True)
    return 0 if record["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
