"""Locate native INT8 feature drift on the existing 32 training diagnostics.

No held-out accuracy feedback, recipe selection, timing study or new detector
configuration. Single-stage FP32 substitutions are internal debugging controls.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
import traceback
import torch

from scripts.diagnose_int8_calibration import diagnostic_ids
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.quantization_diagnostics import (
    CONTROLS, candidate_branch, candidate_trace, feature_metrics,
    quantization_metrics, reference_trace)
from src.pipeline.study_engines import verified_study_engine
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("kitti", "nuscenes"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    record = {"status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "pipeline": "pointpillars", "dataset": args.dataset, "frames": [],
              "study_results": False, "validation_feedback_used": False,
              "accuracy": "not evaluated", "latency": "not benchmarked",
              "recipe_selected": False, "controls": CONTROLS,
              "metric": "Feature drift versus original FP32 on identical encoded training inputs",
              "implementation_sha256": {name: sha256(Path(name)) for name in (
                  "scripts/diagnose_pointpillars_gemm_drift.py",
                  "src/pipeline/quantization_diagnostics.py",
                  "scripts/diagnose_int8_calibration.py",
                  "src/pipeline/study_engines.py",
                  "src/data/kitti_manifest.py")}}
    def save():
        (args.output / "diagnosis.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    def bounded():
        if time.monotonic() - started > 3.8 * 3600:
            raise TimeoutError("Stopped before four hours")
    save()
    try:
        setup_path = Path("experiments/phase_a_setup/2026-10-05-pp-" + args.dataset + "-gemm-int8/setup.json")
        setup = json.loads(setup_path.read_text())
        manifest_path = Path(setup["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        ids = diagnostic_ids(manifest)
        prior_path = Path("experiments/phase_a_setup/2026-10-05-int8-frozen-" + args.dataset + "-minmax/diagnosis.json")
        prior = json.loads(prior_path.read_text())
        if (prior["status"] != "passed" or prior["diagnostic_frame_ids"] != ids
                or prior["manifest_sha256"] != sha256(manifest_path)):
            raise ValueError("Existing frozen diagnostic identities/provenance required")
        files = manifest["files"] + manifest["tables"] if args.dataset == "nuscenes" else [
            row for row in manifest["files"] if row["path"] in {path for frame in ids for path in frame_paths(frame)}]
        if args.dataset == "kitti" and len(files) != 4 * len(ids):
            raise ValueError("Incomplete KITTI diagnostic input manifest")
        integrity = verify_files(Path(manifest["root"]), files)
        if integrity["status"] != "passed":
            raise ValueError("Diagnostic raw-input integrity failed")
        spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_" + args.dataset)
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        original = (PointPillarsPilot(Path("data/kitti").resolve(), (Path("weights") / spec["checkpoint"]).resolve())
                    if args.dataset == "kitti" else PointPillarsNuScenes(manifest_path, "fp32"))
        for hook in getattr(original, "validation_hooks", ()):
            hook.remove()
        original.validation_hooks = []
        candidates = {tier: pointpillars_gemm_from_setup(setup_path, tier).model.backbone_2d for tier in ("fp16", "int8")}
        legacy_path = Path("experiments/phase_a_setup/2026-10-04-pp-" + args.dataset + "-native-calibrated/int8/precision.json")
        legacy_engine_path, legacy = verified_study_engine(legacy_path, spec, manifest_path, "int8")
        mixed = TensorRTBackbone(legacy_engine_path)
        record.update(setup_path=str(setup_path), setup_sha256=sha256(setup_path),
                      manifest_path=str(manifest_path), manifest_sha256=sha256(manifest_path),
                      prior_diagnostic_path=str(prior_path), prior_diagnostic_sha256=sha256(prior_path),
                      diagnostic_frame_ids=ids, frame_role="controller_train, disjoint from calibration and all held-out roles",
                      input_integrity=integrity, gpu=torch.cuda.get_device_name(),
                      historical_mixed={"precision_path": str(legacy_path), "precision_sha256": sha256(legacy_path),
                                        "engine_sha256": sha256(legacy_engine_path), "coverage": legacy["coverage"],
                                        "interpretation": "Context only; historical path differs in partitioning and calibration as well as deconvolution arithmetic"})
        rows = []
        with torch.inference_mode():
            for frame_index, frame in enumerate(ids):
                bounded()
                raw = original.load_frame(frame) if args.dataset == "kitti" else original.load_training_frame(frame)
                batch = original.pfn(original.pillarize(raw))
                if any(key.startswith("gt_") for key in batch):
                    raise ValueError("Ground truth cannot enter diagnostic inference")
                value = batch["spatial_features"].float()
                host = value.contiguous().cpu().numpy()
                item = {"frame": frame, "encoded_input_sha256": hashlib.sha256(host.tobytes()).hexdigest(),
                        "encoded_shape": list(host.shape), "encoded_dtype": str(host.dtype), "comparisons": {}, "quantization": {}}
                ref = reference_trace(original.model.backbone_2d, value)
                def compare(name, actual, expected):
                    metrics = feature_metrics(actual, expected)
                    item["comparisons"][name] = metrics
                    rows.append({"pipeline": "pointpillars", "dataset": args.dataset,
                                 "frame_role": "training_diagnostic", "frame": frame,
                                 "component": name, **{k: v for k, v in metrics.items() if k not in ("shape", "finite")}})
                for tier, backbone in candidates.items():
                    trace = candidate_trace(backbone, value)
                    if frame_index == 0:
                        actual = backbone({"spatial_features": value})["spatial_features_2d"]
                        torch.testing.assert_close(trace["output"], actual, rtol=0, atol=0)
                    compare(tier + "/final", trace["output"], ref["output"])
                    for i in range(3):
                        compare(tier + "/block_" + str(i) + "/propagated", trace["blocks"][i], ref["blocks"][i])
                        compare(tier + "/block_" + str(i) + "/same_input", backbone.engines[i](ref["inputs"][i]), ref["blocks"][i])
                        compare(tier + "/branch_" + str(i) + "/propagated", trace["branches"][i], ref["branches"][i])
                        local_input = trace["blocks"][i]
                        local_original = original.model.backbone_2d.deblocks[i]
                        compare(tier + "/branch_" + str(i) + "/same_input",
                                candidate_branch(backbone, i, local_input), local_original(local_input))
                        if not (i == 0 and backbone.downsample is not None):
                            native = backbone.deblocks[str(i)]
                            native_raw = native[0](local_input)
                            reference_raw = local_original[0](local_input)
                            compare(tier + "/branch_" + str(i) + "/weighted_same_input", native_raw, reference_raw)
                            compare(tier + "/branch_" + str(i) + "/bn_same_input", native[1](native_raw), local_original[1](reference_raw))
                            if tier == "int8":
                                op = native[0]
                                item["quantization"]["branch_" + str(i)] = quantization_metrics(local_input, op.input_scale)
                                if frame_index == 0:
                                    matrix = local_original[0].weight.detach().float().flatten(1)
                                    restored = op.weight[:op.in_channels, :matrix.shape[1]].float() * op.weight_scales
                                    item["quantization"]["branch_" + str(i)]["weight_metrics"] = feature_metrics(restored, matrix)
                    del trace
                for name, (blocks, branches) in CONTROLS.items():
                    control = candidate_trace(candidates["int8"], value, original.model.backbone_2d, blocks, branches)
                    compare("control/" + name, control["output"], ref["output"])
                    if name == "fp32_all":
                        torch.testing.assert_close(control["output"], ref["output"], rtol=0, atol=0)
                    del control
                compare("historical_mixed_int8/final", mixed(value), ref["output"])
                record["frames"].append(item)
                save()
                print(args.dataset, "training diagnostics", frame_index + 1, "/", len(ids), flush=True)
        summaries = {}
        for name in record["frames"][0]["comparisons"]:
            summaries[name] = {}
            for metric in ("relative_l2", "cosine", "norm_ratio", "zero_fraction", "reference_zero_fraction"):
                values = [row["comparisons"][name][metric] for row in record["frames"] if row["comparisons"][name][metric] is not None]
                summaries[name][metric] = {"mean": statistics.mean(values) if values else None,
                                           "std": statistics.pstdev(values) if values else None, "count": len(values)}
        quant_summary = {}
        for name in record["frames"][0]["quantization"]:
            quant_summary[name] = {metric: statistics.mean(values) if values else None for metric in (
                "scale", "absmax", "clipped_fraction", "rounded_to_zero_fraction",
                "nonzero_rounded_to_zero_fraction", "original_zero_fraction")
                for values in [[row["quantization"][name][metric] for row in record["frames"]
                                if row["quantization"][name][metric] is not None]]}
        csv_path = args.output / "feature_drift.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        record.update(status="passed", summary=summaries, quantization_summary=quant_summary,
                      csv_path=str(csv_path), csv_sha256=sha256(csv_path),
                      full_fp32_substitution_exact=True, manual_trace_matches_production=True,
                      finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        save()
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)},
                      elapsed_seconds=time.monotonic() - started)
        (args.output / "error.log").write_text(traceback.format_exc())
        save()
    print(json.dumps({k: record.get(k) for k in ("status", "dataset", "elapsed_seconds", "error")}), flush=True)
    return 0 if record["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
