"""Guarded Phase B job plan, real-data ablation smoke, and per-tier measurement shards."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import traceback

import torch
from scripts.run_phase0 import measure
from src.data.kitti_manifest import (SPLIT_HASHES, frame_paths, sha256, validate_roles, verify_files)
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS, OPENPCDET_COMMIT, check_artifact
from src.pipeline.pilot_results import ResultRow, percentile
from src.pipeline.precision_contract import require_precision_contract
from src.pipeline.nms_workload import nms_workload
from src.pipeline.study_backends import study_harness_from_spec
from src.pipeline.stage_harness import CONDITIONS, STAGES, StageHarness


def job_plan(inventory, manifest, selected):
    rows = []
    entries = {row["id"]: row for row in inventory["configs"]}
    for spec in CONFIGURATIONS:
        if spec["id"] not in selected:
            continue
        config = entries[spec["id"]]
        for tier in PRECISIONS:
            evidence = config["precision"][tier]
            reasons = []
            if not config["artifacts_ready"]:
                reasons.append("Pinned model artifacts not ready")
            if evidence["status"] != "passed":
                reasons.append("Native precision path remains unverified")
            if spec["dataset"] == "nuscenes" and not inventory.get("nuscenes", {}).get("ready"):
                reasons.append("Complete nuScenes multi-sweep data/adapter not yet verified")
            if inventory.get("baseline_accuracy", {}).get(spec["id"], {}).get("status") != "passed":
                reasons.append("Full-validation FP16 accuracy missing")
            if tier in ("fp8", "int8"):
                expected_calibration = (manifest["roles"].get("calibration") if spec["dataset"] == "kitti"
                                        else inventory.get("nuscenes", {}).get("calibration_ids"))
                if not expected_calibration or (evidence.get("calibration") or {}).get("ids") != expected_calibration:
                    reasons.append("Study frozen training-only calibration still requires a dedicated engine build")
            rows.append({"configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
                         "backbone_precision": tier, "setup_smoke_ready": not reasons,
                         "blockers": reasons, "study_run_ready": not reasons and inventory.get("phase_b_ready", False),
                         "frames": len(manifest["roles"]["sweep"]) if spec["dataset"] == "kitti" else inventory.get("nuscenes", {}).get("sweep_frames"),
                         "warmup": 10, "repeats": 100, "energy_samples": 200,
                         "conditions": [list(c) for c in CONDITIONS], "measured": False})
    return rows


def require_study_gate(inventory):
    if (not inventory.get("phase_b_ready") or inventory.get("blockers")
            or inventory.get("phase_a_review") != "passed"):
        raise ValueError("Phase A prerequisites are incomplete; refusing Phase B study measurements")


def verify_kitti_inputs(root, manifest):
    splits = {}
    for name, expected in SPLIT_HASHES.items():
        path = Path("/opt/OpenPCDet/data/kitti/ImageSets") / (name + ".txt")
        if sha256(path) != expected or manifest["official_split_hashes"][name] != expected:
            raise ValueError("Official KITTI split provenance mismatch")
        splits[name] = path.read_text().split()
    pilot = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    validate_roles(manifest["roles"], splits["train"], splits["val"], pilot)
    required = {p for frame in manifest["roles"]["sweep"] for p in frame_paths(frame)}
    records = [item for item in manifest["files"] if item["path"] in required]
    if len(records) != len(required) or {item["path"] for item in records} != required:
        raise ValueError("Frozen sweep lacks exact manifest file coverage")
    result = verify_files(root, records)
    if result["status"] != "passed":
        raise ValueError("Frozen sweep integrity failed: " + str(result))
    return result


def verify_nuscenes_job_inputs(wrapper, manifest, frames):
    from src.data.nuscenes_manifest import lidar_dependencies
    if len(frames) != len(set(frames)) or not set(frames) <= set(manifest["roles"]["sweep"]):
        raise ValueError("nuScenes shard must use unique frozen sweep tokens")
    infos = [wrapper.dataset.infos[wrapper.indices[token]] for token in frames]
    if [info["token"] for info in infos] != frames:
        raise ValueError("Native nuScenes infos/token identity mismatch")
    required = set(lidar_dependencies(infos))
    records = [item for item in manifest["files"] if item["path"] in required]
    if len(records) != len(required) or {item["path"] for item in records} != required:
        raise ValueError("Exact nuScenes shard dependencies missing or duplicated in manifest")
    result = verify_files(Path(manifest["root"]), records + manifest["tables"])
    if result["status"] != "passed":
        raise ValueError("nuScenes shard inputs changed since inventory")
    return {**result, "frame_ids": frames, "lidar_dependency_count": len(required),
            "scope": "Exact selected ten-sweep inputs plus frozen scene tables; "
                     "complete data availability was verified by Phase A inventory"}


def verify_job_artifacts(spec, entry, evidence):
    if entry.get("checkpoint_sha256") != spec["checkpoint_sha256"] or entry.get("config_sha256") != spec["config_sha256"]:
        raise ValueError("Inventory model identity differs from pinned registry")
    for artifact in entry["artifacts"].values():
        if check_artifact(artifact["path"], artifact["expected_sha256"])["status"] != "passed":
            raise ValueError("Model artifact changed since inventory")
    if "engine" in evidence:
        engine = evidence["engine"]
        if check_artifact(engine["path"], engine["expected_sha256"])["status"] != "passed":
            raise ValueError("Engine changed since inventory")
    if evidence.get("source_sha256") and sha256(Path(evidence["source"])) != evidence["source_sha256"]:
        raise ValueError("Precision evidence changed since inventory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--precision-contract", type=Path,
                        help="Reviewed full-grid precision contract; mandatory for measurements/profiling")
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", choices=[s["id"] for s in CONFIGURATIONS], action="append")
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=25, help="Measurement shard size, not the fixed 200–500-frame sweep size")
    parser.add_argument("--core", type=int, help="Pin to one permitted CPU core")
    parser.add_argument("--order-seed", type=int, default=7331,
                        help="Record the condition-order seed; schedule paired tier runs externally")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Two real frames; prediction checks only, no latency/energy")
    mode.add_argument("--run", action="store_true", help="Requires completed Phase A inventory and recorded Phase B review")
    mode.add_argument("--profile-stage", choices=STAGES + ("nms",))
    parser.add_argument("--profile-repeats", type=int, default=100, help="Backbone passes inside the profiled range")
    parser.add_argument("--perf-control", type=Path)
    parser.add_argument("--perf-ack", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserving existing evidence: " + str(args.output))
    inventory = json.loads(args.inventory.read_text())
    manifest = json.loads(args.manifest.read_text())
    selected = args.config or [s["id"] for s in CONFIGURATIONS]
    plan = job_plan(inventory, manifest, selected)
    args.output.mkdir(parents=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "phase_b_setup",
              "status": "planned", "phase_b_ready": inventory.get("phase_b_ready", False),
              "inventory_sha256": sha256(args.inventory), "manifest_sha256": sha256(args.manifest),
              "jobs": plan, "observations": "not evaluated", "study_results": False,
              "phase_a_blockers": inventory.get("blockers", [])}
    def save():
        (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    if not (args.smoke or args.run or args.profile_stage):
        print(json.dumps({"jobs": len(plan), "setup_smoke_ready": sum(j["setup_smoke_ready"] for j in plan),
                          "phase_b_ready": record["phase_b_ready"], "blockers": record["phase_a_blockers"]}, indent=2))
        return 0
    meter = None
    try:
        if args.run or args.profile_stage:
            require_study_gate(inventory)
            if args.precision_contract is None:
                raise ValueError("Reviewed precision contract is required for Phase B measurements/profiling")
            require_precision_contract(args.precision_contract, args.inventory)
            record["precision_contract"] = {
                "path": str(args.precision_contract), "sha256": sha256(args.precision_contract)}
        if args.start_frame < 0 or args.frames < 1:
            raise ValueError("Positive shard size and nonnegative start frame required")
        if (args.run or args.profile_stage) and (len(selected) != 1 or args.precision is None):
            raise ValueError("Measure/profile one configuration and tier per bounded process")
        jobs = [j for j in plan if j["setup_smoke_ready"] and (args.precision is None or j["backbone_precision"] == args.precision)]
        if not jobs or (args.precision and any(not j["setup_smoke_ready"] for j in plan if j["backbone_precision"] == args.precision)):
            raise ValueError("Requested configuration/precision is not ready; inspect the saved plan")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0) or "5080" not in torch.cuda.get_device_name():
            raise RuntimeError("BMQ is committed to one RTX 5080")
        core = args.core if args.core is not None else min(os.sched_getaffinity(0))
        if core not in os.sched_getaffinity(0):
            raise ValueError("Requested CPU core is outside the allowed affinity")
        os.sched_setaffinity(0, {core})
        torch.set_num_threads(1); torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        record.update(gpu=torch.cuda.get_device_name(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                      torch=str(torch.__version__), tf32=False, smoke=args.smoke,
                      implementation_sha256={str(p): sha256(p) for p in [
                          Path(__file__), Path("scripts/run_phase0.py"),
                          *Path("src/metrics").glob("*.py"), *Path("src/data").glob("*.py"),
                          *Path("src/profiling").glob("*.py"), *Path("src/pipeline").glob("*.py")]},
                      input_integrity=verify_kitti_inputs(args.root, manifest))
        actual_commit = subprocess.check_output(["git", "-C", "/opt/OpenPCDet", "rev-parse", "HEAD"], text=True).strip()
        if actual_commit != OPENPCDET_COMMIT or inventory.get("openpcdet_commit") != actual_commit:
            raise ValueError("OpenPCDet revision differs from pinned study")
        deadline = time.monotonic() + 3.9 * 3600
        rng = random.Random(args.order_seed); rng.shuffle(jobs)
        record["condition_order_seed"] = args.order_seed
        record["checks"] = []
        with torch.inference_mode():
            for job in jobs:
                spec = next(s for s in CONFIGURATIONS if s["id"] == job["configuration"])
                entry = next(s for s in inventory["configs"] if s["id"] == spec["id"])
                evidence = entry["precision"][job["backbone_precision"]]
                verify_job_artifacts(spec, entry, evidence)
                record.setdefault("executed_jobs", []).append({"configuration": spec["id"],
                    "precision": job["backbone_precision"], "checkpoint_sha256": spec["checkpoint_sha256"],
                    "config_sha256": spec["config_sha256"], "precision_evidence": evidence})
                harness = study_harness_from_spec(spec, job["backbone_precision"], args.root.resolve(), evidence)
                if spec["dataset"] == "nuscenes":
                    from src.data.nuscenes_manifest import scene_split_identity
                    nusc_manifest_path = Path(evidence["data_manifest"])
                    nusc_manifest = json.loads(nusc_manifest_path.read_text())
                    if (sha256(nusc_manifest_path) != inventory["nuscenes"]["source_sha256"]
                            or nusc_manifest["official_scene_splits_sha256"] != scene_split_identity()):
                        raise ValueError("nuScenes frozen manifest changed since inventory")
                    record["nuscenes_manifest_sha256"] = sha256(nusc_manifest_path)
                    ids = nusc_manifest["roles"]["sweep"]
                else:
                    ids = manifest["roles"]["sweep"]
                chosen = ids[:2] if args.smoke else ids[args.start_frame:args.start_frame + args.frames]
                if not chosen or (not args.smoke and len(chosen) != min(args.frames, len(ids) - args.start_frame)):
                    raise ValueError("Measurement shard outside the frozen frame list")
                if spec["dataset"] == "nuscenes":
                    record["nuscenes_input_integrity"] = verify_nuscenes_job_inputs(harness.wrapper, nusc_manifest, chosen)
                harness.check_frame(harness.load_frame(chosen[0]))
                harness.remove_diagnostics()
                record["gpu_state_before"] = subprocess.check_output([
                    "nvidia-smi", "--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                    "--format=csv"], text=True).strip()
                if args.run:
                    from src.metrics.energy import EnergyMeter
                    if meter: meter.close()
                    meter = EnergyMeter()
                    record["idle_energy"] = meter.idle
                rows, samples, energies = [], [], []
                record.setdefault("gpu_state_by_frame", [])
                for index, frame in enumerate(chosen):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Stopped before four hours; review before continuing")
                    raw = harness.load_frame(frame)  # disk I/O is outside timed functions
                    cached, head_batch, detections = harness.check_frame(raw)
                    record["checks"].append({"configuration": spec["id"], "precision": job["backbone_precision"],
                                             "frame": frame, "prediction_preserving_ablations": list(STAGES),
                                             "native_forward_equivalent": True, "isolated_nms_equivalent": True, "numerical_check": harness.validation,
                                             "detections": detections})
                    record["checks"][-1]["postprocessing_workload"] = nms_workload(
                        head_batch, harness.model.model_cfg.POST_PROCESSING)
                    if args.smoke:
                        save()
                        continue
                    if args.run:
                        active = subprocess.check_output([
                            "nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            text=True).strip().splitlines()
                        if len(set(active)) > 1:
                            raise RuntimeError("Competing GPU compute process detected; refusing timing")
                        record["gpu_state_by_frame"].append({"frame": frame, "before": subprocess.check_output([
                            "nvidia-smi", "--id=0",
                            "--query-gpu=uuid,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                            "--format=csv"], text=True).strip()})
                    if args.profile_stage:
                        from src.profiling.hardware import counter_control
                        stage = args.profile_stage
                        function = (lambda: harness.model.post_processing(dict(head_batch))[0]) if stage == "nms" else (
                            lambda: getattr(harness, stage)(dict(raw if stage == "preprocess" else cached[STAGES[STAGES.index(stage)-1]])))
                        for _ in range(10): function()
                        torch.cuda.synchronize()
                        if args.perf_control: counter_control(args.perf_control, args.perf_ack, "enable")
                        try:
                            for _ in range(args.profile_repeats):
                                with torch.cuda.nvtx.range("bmq_backbone" if stage == "backbone" else "bmq_" + stage):
                                    function()
                            torch.cuda.synchronize()
                        finally:
                            if args.perf_control: counter_control(args.perf_control, args.perf_ack, "disable")
                        break
                    conditions = list(CONDITIONS); rng.shuffle(conditions)
                    for kind, stage in conditions:
                        function = harness.condition(raw, kind, stage, cached, head_batch)
                        wall, cuda = measure(function, 10, 100, deadline)
                        energy = meter.measure(function, deadline)
                        rows.append(ResultRow(frame, job["backbone_precision"], stage, kind,
                            statistics.median(wall), percentile(wall, .95), statistics.median(cuda), 100, 10,
                            experiment="phase_b_characterization", pipeline=spec["pipeline"], dataset=spec["dataset"],
                            backend=harness.backend, gpu_energy_mj=energy["gpu_idle_subtracted_mj_per_iteration"],
                            cpu_energy_mj=energy["cpu_package_idle_subtracted_mj_per_iteration"],
                            cuda_p95_ms=percentile(cuda, .95)).to_dict())
                        samples.extend({"frame_id": frame, "precision": job["backbone_precision"],
                            "measurement": kind, "stage": stage, "repeat": i, "wall_ms": w, "cuda_ms": c}
                            for i, (w, c) in enumerate(zip(wall, cuda)))
                        energies.append({"frame_id": frame, "precision": job["backbone_precision"],
                                         "measurement": kind, "stage": stage, **energy})
                    # Persist each complete frame; an interrupted shard never becomes a passed result.
                    for filename, values in (("results.csv", rows), ("samples.csv", samples)):
                        with (args.output / filename).open("w", newline="") as stream:
                            writer = csv.DictWriter(stream, fieldnames=values[0]); writer.writeheader(); writer.writerows(values)
                    (args.output / "energy.json").write_text(json.dumps(energies, indent=2) + "\n")
                    record["gpu_state_by_frame"][-1]["after"] = subprocess.check_output([
                        "nvidia-smi", "--id=0",
                        "--query-gpu=uuid,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                        "--format=csv"], text=True).strip()
                    record.update(completed_frames=index + 1, study_results=True)
                    save()
                del harness
                torch.cuda.empty_cache()
        record.update(status="passed", kind="phase_b_ablation_smoke" if args.smoke else ("phase_b_profile_worker" if args.profile_stage else "phase_b_measurement_shard"),
                      boundary="Preloaded raw LiDAR -> FOV filtering/preprocessing/transfer -> encoder -> complete adjustable backbone -> head+GPU NMS; disk reads excluded",
                      accuracy="not evaluated in this runner", finished_utc=datetime.now(timezone.utc).isoformat())
        if args.run:
            record.update(result_sha256=sha256(args.output / "results.csv"), sample_sha256=sha256(args.output / "samples.csv"))
            (args.output / "energy_windows.json").write_text(json.dumps(meter.raw_windows, indent=2) + "\n")
            record["energy_sha256"] = sha256(args.output / "energy.json")
            record["energy_windows_sha256"] = sha256(args.output / "energy_windows.json")
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        (args.output / "error.log").write_text(traceback.format_exc())
    finally:
        if meter: meter.close()
        save()
    print(json.dumps({"status": record["status"], "checks": len(record.get("checks", [])),
                      "study_results": record["study_results"], "error": record.get("error")}, indent=2))
    return 0 if record["status"] == "passed" else 2

if __name__ == "__main__":
    raise SystemExit(main())
