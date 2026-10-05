"""Bounded training-only integration of all eligible native SECOND sparse INT8 layers.

Ineligible sparse and all dense layers remain FP32. This is partial coverage,
not study-ready complete-backbone precision support or a detector AP result.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import torch

from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.blackwell_runtime import nvrtc_identity
from src.pipeline.second import SecondKitti
from src.pipeline.sparse_int8 import AuditedSparseInt8, aligned_features
from src.pipeline.stage_harness import validate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "pipeline": "second", "dataset": "kitti", "study_results": False,
              "native_backbone_precision_verified": False, "accuracy": "not evaluated",
              "latency": "not benchmarked", "scope": "All eligible sparse INT8 layers; other sparse/dense layers remain FP32",
              "frames": [], "source": "https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md"}
    def save():
        (args.output / "integration.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    try:
        from spconv.pytorch.conv import SparseConvolution
        record["compiler"] = nvrtc_identity()
        record["implementation_sha256"] = {str(p): sha256(p) for p in
            (Path(__file__), Path("src/pipeline/sparse_int8.py"), Path("src/pipeline/blackwell_runtime.py"))}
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
        eligible = {n: m for n, m in layers.items() if not (m.in_channels % 32 or m.out_channels % 32)}
        ranges = {n: {"input_absmax": 0., "output_absmax": 0.} for n in eligible}
        handles = []
        def capture(name):
            def hook(module, inputs, output):
                ranges[name]["input_absmax"] = max(ranges[name]["input_absmax"], float(inputs[0].features.abs().max()))
                ranges[name]["output_absmax"] = max(ranges[name]["output_absmax"], float(output.features.abs().max()))
            return hook
        for name, layer in eligible.items():
            handles.append(layer.register_forward_hook(capture(name)))
        with torch.inference_mode():
            for i, frame in enumerate(ids):
                if time.monotonic() - started > 3.8 * 3600:
                    raise TimeoutError("Stopped before four hours")
                wrapper.run(wrapper.load_frame(frame))
                if (i + 1) % 25 == 0:
                    print("Calibrated SECOND", i + 1, flush=True)
        for handle in handles:
            handle.remove()
        references = {}
        with torch.inference_mode():
            for frame in ids[:3]:
                raw = wrapper.load_frame(frame)
                batch = wrapper.model.vfe(wrapper.pillarize(raw))
                out = wrapper.model.backbone_3d(batch)
                tensor = out["encoded_spconv_tensor"]
                references[frame] = (tensor.indices.clone(), tensor.features.clone())
        adapters = {}
        for name, layer in eligible.items():
            values = ranges[name]
            adapter = AuditedSparseInt8(layer, max(values["input_absmax"] / 127, 1e-8),
                                      max(values["output_absmax"] / 127, 1e-8), name).eval()
            parent_name, child = name.rsplit(".", 1)
            parent = wrapper.model.backbone_3d.get_submodule(parent_name)
            parent._modules[child] = adapter
            adapters[name] = adapter
        record.update(calibration_ranges=ranges, native_sparse_layers=list(eligible),
                      sparse_fallback_layers=[n for n in layers if n not in eligible],
                      dense_fallback_layers=[n for n, m in wrapper.model.backbone_2d.named_modules()
                                             if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))])
        with torch.inference_mode():
            for frame in ids[:3]:
                predictions = wrapper.run(wrapper.load_frame(frame))
                validate_predictions(predictions, len(wrapper.config.CLASS_NAMES))
                batch = wrapper.model.vfe(wrapper.pillarize(wrapper.load_frame(frame)))
                tensor = wrapper.model.backbone_3d(batch)["encoded_spconv_tensor"]
                output = tensor.features
                indices, values = references[frame]
                reference = aligned_features(indices, values, tensor.indices, tensor.spatial_shape, tensor.batch_size)
                record["frames"].append({"frame": frame, "status": "passed",
                    "finite_predictions": True, "detections": len(predictions[0]["pred_scores"]),
                    "backbone_relative_l2_vs_fp32": float((output - reference).norm() / reference.norm()),
                    "layers": {n: adapter.checks[-1] for n, adapter in adapters.items()}})
                save()
        record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started,
                      native_sparse_layer_count=len(adapters), total_sparse_layer_count=len(layers))
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        (args.output / "error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k: record.get(k) for k in ("status", "native_sparse_layer_count", "total_sparse_layer_count", "error")}), flush=True)
    return 0 if record["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
