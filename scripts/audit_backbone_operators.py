"""Capture real training-frame backbone operator shapes; no performance or AP claims."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import time
import traceback

import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.data.nuscenes_manifest import lidar_dependencies
from src.pipeline.configurations import CONFIGURATIONS, OPENPCDET_COMMIT, check_artifact
from src.pipeline.stage_harness import validate_predictions

KITTI_MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
NUSC_MANIFEST = Path("experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json")


def training_ids(manifest):
    roles = manifest["roles"]
    ids = roles["calibration"][:3]
    heldout = set().union(*(set(roles.get(r, [])) for r in
                            ("full_validation", "controller_validation", "controller_test")))
    if (len(ids) != 3 or len(set(ids)) != 3 or not set(ids) <= set(roles["controller_train"])
            or set(ids) & heldout):
        raise ValueError("Operator audit requires three frozen disjoint training frames")
    return ids


def tensor_metadata(value):
    if isinstance(value, torch.Tensor):
        return [{"shape": list(value.shape), "dtype": str(value.dtype),
                 "cuda": value.is_cuda, "quantized": value.is_quantized}]
    if hasattr(value, "features") and isinstance(value.features, torch.Tensor):
        return tensor_metadata(value.features)
    if isinstance(value, (tuple, list)):
        return [item for v in value for item in tensor_metadata(v)]
    if isinstance(value, dict):
        return [item for v in value.values() for item in tensor_metadata(v)]
    return []


def audit_model(spec, started):
    from spconv.pytorch.conv import SparseConvolution
    manifest_path = NUSC_MANIFEST if spec["dataset"] == "nuscenes" else KITTI_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    ids = training_ids(manifest)
    config_path = Path(spec.get("config_root", "/opt/OpenPCDet/tools/cfgs")) / spec["config"]
    if check_artifact(config_path, spec["config_sha256"])["status"] != "passed":
        raise ValueError("Pinned operator audit configuration changed")
    checkpoint = Path("weights") / spec["checkpoint"]
    if check_artifact(checkpoint, spec["checkpoint_sha256"])["status"] != "passed":
        raise ValueError("Pinned operator audit checkpoint changed")
    if spec["id"] == "pointpillars_kitti":
        from src.pipeline.pointpillars import PointPillarsPilot
        wrapper = PointPillarsPilot(Path("data/kitti").resolve(), checkpoint)
    elif spec["id"] == "second_kitti":
        from src.pipeline.second import SecondKitti
        wrapper = SecondKitti(Path("data/kitti").resolve(), "fp32")
    elif spec["id"] == "dsvt_kitti":
        from src.pipeline.dsvt import DSVTKitti
        wrapper = DSVTKitti(Path("data/kitti").resolve(), "fp32")
    else:
        from src.pipeline.nuscenes import PointPillarsNuScenes
        wrapper = PointPillarsNuScenes(manifest_path, "fp32")
    if spec["dataset"] == "kitti":
        required = {p for frame in ids for p in frame_paths(frame)}
        records = [r for r in manifest["files"] if r["path"] in required]
        if len(records) != len(required):
            raise ValueError("Training frame manifest coverage missing")
        integrity = verify_files(Path("data/kitti"), records)
    else:
        # Reader hashes its train infos; verify the actual ten-sweep dependencies before inference.
        wrapper.load_calibration_frame(ids[0])
        infos = [wrapper.calibration_reader.infos[wrapper.calibration_indices[t]] for t in ids]
        required = set(lidar_dependencies(infos))
        records = [r for r in manifest["files"] if r["path"] in required]
        if len(records) != len(required):
            raise ValueError("Training sweep manifest coverage missing")
        integrity = verify_files(Path(manifest["root"]), records)
    if integrity["status"] != "passed":
        raise ValueError("Training operator input integrity failed")

    weighted_types = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d,
                      torch.nn.MultiheadAttention, SparseConvolution)
    norm_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.LayerNorm)
    rows, handles, source_files = {}, [], set()
    current_frame = [None]
    for backbone in spec["backbone_modules"]:
        for local_name, module in getattr(wrapper.model, backbone).named_modules():
            if not isinstance(module, weighted_types + norm_types):
                continue
            name = backbone + "." + local_name
            weighted = isinstance(module, weighted_types)
            row = {"name": name, "class": type(module).__name__,
                   "kind": "weighted" if weighted else "normalization",
                   "parameters": {n: {"shape": list(p.shape), "dtype": str(p.dtype), "cuda": p.is_cuda}
                                  for n, p in module.named_parameters(recurse=False)},
                   "calls": [], "accumulator_precision": "not measured",
                   "instruction_evidence": "not captured by this shape audit"}
            if isinstance(module, SparseConvolution):
                row["channels"] = [int(module.in_channels), int(module.out_channels)]
                row["existing_spconv_int8_channel_eligible"] = (
                    module.in_channels % 32 == 0 and module.out_channels % 32 == 0)
            if hasattr(module, "kernel_size"):
                row["kernel_size"] = [int(v) for v in module.kernel_size]
            source_files.add(Path(inspect.getfile(type(module))))
            rows[name] = row
            def capture(m, args, kwargs, output, name=name):
                inputs = tensor_metadata((args, kwargs))
                outputs = tensor_metadata(output)
                if any(not v["cuda"] for v in inputs + outputs if v["dtype"].startswith("torch.float")):
                    raise ValueError("CPU floating data in audited backbone operator")
                rows[name]["calls"].append({"frame": current_frame[0], "inputs": inputs, "outputs": outputs})
            handles.append(module.register_forward_hook(capture, with_kwargs=True))
    try:
        frames = []
        with torch.inference_mode():
            for frame in ids:
                if time.monotonic() - started > 900:
                    raise TimeoutError("Operator shape audit exceeded 15-minute bound")
                current_frame[0] = frame
                raw = (wrapper.load_calibration_frame(frame) if spec["dataset"] == "nuscenes"
                       else wrapper.load_frame(frame))
                predictions = wrapper.run(raw)
                validate_predictions(predictions, len(wrapper.config.CLASS_NAMES),
                                     box_dimensions=9 if spec["dataset"] == "nuscenes" else 7)
                torch.cuda.synchronize()
                frames.append({"frame": frame, "finite_predictions": True,
                               "detections": len(predictions[0]["pred_scores"])})
        # MHA executes its output projection functionally, bypassing child forward hooks.
        for name, row in rows.items():
            if row["class"] == "MultiheadAttention" and row["calls"]:
                child = rows.get(name + ".out_proj")
                if child is None:
                    raise ValueError("Missing MHA output projection in operator inventory")
                child["functional_parent"] = name
                child["coverage_note"] = (
                    "Parent MHA invoked; child Linear.forward is bypassed. Parent invocation alone "
                    "does not prove selected functional projection kernel or accumulation.")
                row["functional_math"] = [
                    "Q/K/V projection", "QK transpose matmul", "softmax",
                    "attention-value matmul", "output projection"]
        uncovered = [r["name"] for r in rows.values()
                     if not r["calls"] and not r.get("functional_parent")]
        if uncovered:
            raise ValueError("Unexplained uncalled backbone operators: " + repr(uncovered))
        weighted = [r for r in rows.values() if r["kind"] == "weighted"]
        result = {"configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
                  "reference_precision": "fp32", "status": "passed",
                  "manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
                  "checkpoint_sha256": sha256(checkpoint), "config_sha256": sha256(config_path),
                  "training_frame_ids": ids,
                  "input_integrity": integrity, "frames": frames, "operators": list(rows.values()),
                  "weighted_module_entries": len(weighted),
                  "weighted_module_class_counts": dict(Counter(r["class"] for r in weighted)),
                  "functional_children": [r["name"] for r in weighted if r.get("functional_parent")],
                  "source_sha256": {str(p): sha256(p) for p in sorted(source_files)},
                  "claim_limit": "Real shapes/reference execution only; no new tier is validated."}
    finally:
        for handle in handles:
            handle.remove()
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "training_backbone_operator_inventory", "status": "running",
              "study_results": False, "accuracy": "not evaluated", "latency": "not benchmarked",
              "phase_b_ready": False, "new_precision_cells_validated": 0, "configurations": []}
    def save():
        (args.output / "operators.json").write_text(json.dumps(report, indent=2) + "\n")
    save()
    try:
        import spconv.pytorch.cppcore as cppcore
        import cumm.dtypes as dtypes
        from src.pipeline.blackwell_runtime import nvrtc_identity
        report["compiler"] = nvrtc_identity()
        report.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                      software={n: importlib.metadata.version(n) for n in
                                ("torch", "spconv-cu126", "cumm-cu126", "tensorrt_cu12")},
                      backend_dtype_map={str(k): v for k, v in cppcore._TORCH_DTYPE_TO_TV.items()},
                      backend_source_sha256={str(Path(inspect.getfile(m))): sha256(Path(inspect.getfile(m)))
                                             for m in (cppcore, dtypes)})
        if report["capability"] != [12, 0] or "5080" not in report["gpu"]:
            raise ValueError("Operator audit requires the committed RTX 5080")
        commit = subprocess.check_output(["git", "-C", "/opt/OpenPCDet", "rev-parse", "HEAD"], text=True).strip()
        if commit != OPENPCDET_COMMIT:
            raise ValueError("OpenPCDet revision changed")
        report["openpcdet_commit"] = commit
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        report["tf32"] = False
        report["implementation_sha256"] = {str(p): sha256(p) for p in
            (Path(__file__).relative_to(Path.cwd()), *sorted(Path("src/pipeline").glob("*.py")))}
        for spec in CONFIGURATIONS:
            report["configurations"].append(audit_model(spec, started))
            save()
            print("Audited operators:", spec["id"], flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        (args.output / "error.log").write_text(traceback.format_exc())
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = time.monotonic() - started
    save()
    print(json.dumps({"status": report["status"], "configs": len(report["configurations"]),
                      "new_precision_cells_validated": 0, "error": report.get("error")}, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
