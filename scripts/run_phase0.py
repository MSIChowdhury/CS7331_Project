"""Phase 0 only: real native FP16/INT8 backbone timing and cached stage ablations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.pipeline.pilot_results import ResultRow, compute_hours, percentile
from src.pipeline.pointpillars import PointPillarsPilot, STAGES
from src.pipeline.tensorrt_backbone import build_engines, TensorRTBackbone


def measure(function, warmup, repeats, deadline):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    wall, cuda = [], []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        if time.monotonic() >= deadline:
            raise TimeoutError("Phase 0 stopped before four hours; review before continuing")
        torch.cuda.synchronize()
        tick = time.perf_counter()
        start.record()
        function()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - tick) * 1000)
        cuda.append(start.elapsed_time(end))
    return wall, cuda


def assert_predictions_match(actual, expected):
    if len(actual) != len(expected):
        raise AssertionError("Cached ablation changed the prediction batch size")
    for left, right in zip(actual, expected):
        for key in ("pred_boxes", "pred_scores", "pred_labels"):
            torch.testing.assert_close(left[key], right[key], rtol=1e-5, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/pointpillar.pth"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("experiments/phase_0_pilot/data_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/phase_0_pilot/run"))
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 frames, not a pilot result")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This pilot requires the RTX 5080 / sm_120 CUDA device")
    if "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("Study scope is RTX 5080 only")
    manifest = json.loads(args.manifest.read_text())
    eval_ids, calibration_ids = manifest["evaluation_ids"], manifest["calibration_ids"]
    if set(eval_ids) & set(calibration_ids) or not 50 <= len(eval_ids) <= 100:
        raise ValueError("Need 50–100 fixed validation frames disjoint from calibration")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != manifest["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint hash differs from the downloaded manifest")
    for entry in manifest["files"]:
        path = args.root / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Input hash differs from the downloaded manifest: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    output_csv = args.output / ("smoke.csv" if args.smoke else "results.csv")
    if output_csv.exists():
        raise FileExistsError(f"Preserving existing results: {output_csv}; choose a new --output")
    torch.manual_seed(7331)
    np.random.seed(7331)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = PointPillarsPilot(args.root.resolve(), args.checkpoint.resolve())
    cache = args.output / "cache"
    # Rebuild per run: engine calibration and weights cannot silently go stale.
    torch.cuda.synchronize()
    # Upstream custom NMS launches on CUDA's default stream. Keep OpenPCDet
    # there; the TensorRT adapter explicitly synchronizes its dedicated stream.
    with torch.inference_mode():
        build_engines(pipeline, (pipeline.load_frame(i) for i in calibration_ids), cache)
        for precision in ("fp16", "int8"):
            shutil.copyfile(cache / f"layers_{precision}.json",
                            args.output / f"layers_{precision}.json")
        if args.build_only:
            return
        engines = {p: TensorRTBackbone(cache / f"backbone_{p}.engine") for p in ("fp16", "int8")}
        # Validate the graph at matching FP32 precision. Record reduced-precision
        # drift separately rather than mistaking it for an export failure.
        batch = pipeline.pfn(pipeline.pillarize(pipeline.load_frame(calibration_ids[0])))
        reference = pipeline.model.backbone_2d(dict(batch))["spatial_features_2d"]
        export_check = TensorRTBackbone(cache / "backbone_fp32_check.engine")
        fp32_check = export_check(batch["spatial_features"])
        export_error = (fp32_check-reference).norm()/reference.norm().clamp_min(1e-12)
        if not torch.isfinite(fp32_check).all() or export_error.item() > 1e-3:
            raise RuntimeError(f"FP32 export validation failed: relative L2={export_error.item()}")
        fp16 = engines["fp16"](batch["spatial_features"])
        relative_error = (fp16 - reference).norm() / reference.norm().clamp_min(1e-12)
        if not torch.isfinite(fp16).all() or fp16.abs().max().item() == 0:
            raise RuntimeError("FP16 output is nonfinite or identically zero")
        int8 = engines["int8"](batch["spatial_features"])
        if not torch.isfinite(int8).all() or int8.abs().max().item() == 0:
            raise RuntimeError("INT8 output is nonfinite or identically zero")
        int8_error = (int8-reference).norm()/reference.norm().clamp_min(1e-12)
        metadata = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            checkpoint_sha256=manifest["checkpoint"]["sha256"],
            engine_sha256={p: hashlib.sha256((cache / f"backbone_{p}.engine").read_bytes()).hexdigest()
                           for p in ("fp16", "int8")},
            gpu=torch.cuda.get_device_name(), compute_capability=list(torch.cuda.get_device_capability()),
            torch=torch.__version__, cuda=torch.version.cuda, smoke=args.smoke,
            installed_packages={d.metadata["Name"]: d.version
                                for d in importlib.metadata.distributions() if d.metadata["Name"]},
            host_platform=platform.platform(), cpu_affinity=sorted(os.sched_getaffinity(0)),
            torch_cpu_threads=torch.get_num_threads(),
            gpu_state_before=subprocess.check_output([
                "nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used",
                "--format=csv"], text=True).strip(),
            implementation_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__), *Path("src/pipeline").glob("*.py")]},
            fp16_relative_l2=relative_error.item(),
            int8_relative_l2=int8_error.item(), fp32_export_relative_l2=export_error.item(),
            accuracy_caveat="Latency-only pilot. Reduced-precision activation drift is "
                            "recorded, not interpreted as validated detection quality.",
            precision_scope="backbone_2d only; PFN and head remain FP32 in both conditions",
            boundary="Preloaded raw points -> FOV filter, voxelize, transfer -> PFN+scatter "
                     "-> TRT backbone -> head+GPU NMS. Disk I/O excluded.",
            timing="Synchronized wall time includes CPU; CUDA events also recorded. "
                   "Marginal ablations are signed and not assumed additive.")
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        frames = [pipeline.load_frame(i) for i in (eval_ids[:2] if args.smoke else eval_ids)]
        pipeline.engine = None
        expected = pipeline.model(pipeline.pillarize(frames[0]))[0]
        assert_predictions_match(pipeline.run(frames[0]), expected)
        warmup, repeats = (1, 3) if args.smoke else (10, 100)
        deadline = time.monotonic() + 3.9 * 3600
        rng = random.Random(7331)
        rows = []
        with output_csv.open("x", newline="") as stream, (args.output / "samples.csv").open("x", newline="") as raw_stream:
            writer = None
            raw_writer = csv.writer(raw_stream)
            raw_writer.writerow(["frame_id", "precision", "measurement", "stage", "repeat", "wall_ms", "cuda_ms"])
            for index, raw in enumerate(frames):
                tiers = ["fp16", "int8"]
                rng.shuffle(tiers)
                for precision in tiers:
                    pipeline.engine = engines[precision]
                    cached = pipeline.cache_stages(raw)
                    if args.smoke or index == 0:
                        reference_predictions = pipeline.run(raw)
                        for stage in STAGES:
                            assert_predictions_match(pipeline.run(raw, stage, cached),
                                                     reference_predictions)
                    head_batch = pipeline.model.dense_head(dict(cached["backbone"]))
                    torch.cuda.synchronize()
                    # NMS-only measurement avoids calling head+NMS time "NMS".
                    conditions = [("full", "full"), ("isolated", "nms")] + [("ablation", s) for s in STAGES]
                    rng.shuffle(conditions)
                    for kind, stage in conditions:
                        skip = stage if kind == "ablation" else None
                        function = (lambda: pipeline.model.post_processing(dict(head_batch))) if kind == "isolated" else (lambda: pipeline.run(raw, skip, cached))
                        wall, cuda = measure(function,
                                             warmup, repeats, deadline)
                        row = ResultRow(raw["frame_id"], precision, stage, kind,
                                        statistics.median(wall), percentile(wall, .95),
                                        statistics.median(cuda), repeats, warmup)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row.to_dict()))
                            writer.writeheader()
                        writer.writerow(row.to_dict())
                        rows.append(row)
                        raw_writer.writerows((raw["frame_id"], precision, kind, stage, i, w, c)
                                             for i, (w, c) in enumerate(zip(wall, cuda)))
                        stream.flush()
                        raw_stream.flush()
                print(f"Measured {index + 1}/{len(frames)} frames", flush=True)
    if not args.smoke:
        full = [row.latency_median_ms for row in rows if row.measurement == "full"]
        (args.output / "compute_estimate.json").write_text(json.dumps(compute_hours(full), indent=2) + "\n")
        print("Pilot measurements complete. Review results with Sameer before advancing.")


if __name__ == "__main__":
    main()
