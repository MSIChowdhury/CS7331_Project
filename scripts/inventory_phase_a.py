"""Generate a pinned four-config readiness matrix with current file verification."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from src.data.kitti_manifest import availability, validate_roles, verify_files, sha256, SPLIT_HASHES, frame_paths
from scripts.check_backbone_precision import convolution_coverage
from src.pipeline.configurations import (CONFIGURATIONS, DATASET_CONFIG_HASHES,
                                         OPENPCDET_COMMIT, PRECISIONS, check_artifact)


def precision_evidence(path, spec):
    record = json.loads(path.read_text())
    expected = spec["checkpoint_sha256"]
    if (record.get("pipeline") != spec["pipeline"] or record.get("dataset") != spec["dataset"]
            or record.get("checkpoint_sha256") != expected
            or record.get("openpcdet_commit") != OPENPCDET_COMMIT
            or record.get("config_sha256") != spec["config_sha256"]
            or record.get("dataset_config_sha256") != DATASET_CONFIG_HASHES[spec["dataset_config"]]):
        return {"status": "blocked", "reason": "Precision evidence provenance mismatch", "source": str(path)}
    engine = path.parent / "cache" / ("backbone_" + record["requested_precision"] + ".engine")
    inspector = path.parent / ("layers_" + record["requested_precision"] + ".json")
    if not inspector.is_file():
        return {"status": "blocked", "reason": "Missing inspector evidence", "source": str(path)}
    inspection = check_artifact(inspector, record.get("inspector_sha256"))
    verification = check_artifact(engine, record.get("engine_sha256"))
    execution = record.get("execution", {})
    coverage = convolution_coverage(json.loads(inspector.read_text()), record["requested_precision"])
    consistent = (coverage["native_convolution_layers"] == record.get("coverage", {}).get("native_convolution_layers")
                  and coverage["convolution_layers"] == record.get("coverage", {}).get("convolution_layers"))
    passed = (record.get("status") == "passed" and verification["status"] == "passed"
              and inspection["status"] == "passed" and execution.get("finite")
              and execution.get("finite_predictions")
              and coverage["native_convolution_layers"] > 0 and consistent)
    return {"status": "passed" if passed else "blocked", "source": str(path),
            "source_sha256": sha256(path), "engine": verification, "inspector": inspection,
            "coverage": record.get("coverage"), "accuracy": "unmeasured"}


def verified_dsvt_fp16_execution(evidence, spec):
    execution = evidence.get("backbone_execution", {})
    expected = {"vfe": "torch.float32", "head_input": "torch.float32",
                "backbone_3d": "torch.float16", "backbone_2d": "torch.float16"}
    return (evidence.get("backbone_precision") == "fp16"
            and evidence.get("completed_inference_frames") == 3769
            and evidence.get("dataset_config_sha256") == spec["dataset_config_sha256"]
            and all(execution.get(stage, {}).get("dtype") == dtype
                    and execution.get(stage, {}).get("cuda") for stage, dtype in expected.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study-manifest", type=Path, required=True)
    parser.add_argument("--precision-evidence", type=Path, action="append", default=[])
    parser.add_argument("--second-smoke", type=Path)
    parser.add_argument("--accuracy-evidence", type=Path, action="append", default=[])
    parser.add_argument("--kitti", type=Path, default=Path("data/kitti"))
    parser.add_argument("--nuscenes", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    actual_commit = subprocess.check_output(["git", "-C", "/opt/OpenPCDet", "rev-parse", "HEAD"], text=True).strip()
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "phase_a_inventory",
              "openpcdet_commit": actual_commit, "pinned_commit_matches": actual_commit == OPENPCDET_COMMIT,
              "configs": [], "phase_b_ready": False, "phase_a_review": "pending",
              "notes": ["Setup and explicitly supplied native accuracy evidence; no Observations E1–E4.",
                        "Precision types/enums alone are never counted as kernel support.",
                        "SECOND is the previously authorized sparse-CNN substitution."]}
    upstream = Path("/opt/OpenPCDet/tools/cfgs")
    for spec in CONFIGURATIONS:
        row = dict(spec)
        config_root = Path(spec.get("config_root", upstream))
        row["artifacts"] = {
            "config": check_artifact(config_root / (spec["config"] or "unresolved_dsvt_kitti.yaml"),
                                     spec["config_sha256"]),
            "dataset_config": check_artifact(config_root / "dataset_configs" / spec["dataset_config"],
                                            spec.get("dataset_config_sha256", DATASET_CONFIG_HASHES[spec["dataset_config"]])),
            "checkpoint": check_artifact(args.weights / spec["checkpoint"], spec["checkpoint_sha256"]),
        }
        row["artifacts_ready"] = report["pinned_commit_matches"] and all(
            a["status"] == "passed" for a in row["artifacts"].values())
        row["precision"] = {p: {"status": "unverified"} for p in PRECISIONS}
        if spec["id"] == "pointpillars_kitti":
            pilot_root = Path("experiments/phase_0_pilot/run")
            metadata = json.loads((pilot_root / "metadata.json").read_text())
            for tier in ("fp16", "int8"):
                engine_check = check_artifact(pilot_root / "cache" / ("backbone_" + tier + ".engine"),
                                             metadata["engine_sha256"][tier])
                valid = metadata["checkpoint_sha256"] == spec["checkpoint_sha256"] and engine_check["status"] == "passed"
                row["precision"][tier] = {"status": "passed" if valid else "blocked",
                    "source": str(pilot_root), "engine": engine_check,
                    "scope": "Historical pilot native execution with disclosed fallbacks; accuracy unmeasured"}
            for path in args.precision_evidence:
                evidence = json.loads(path.read_text())
                if evidence.get("pipeline") == spec["pipeline"] and evidence.get("dataset") == spec["dataset"]:
                    row["precision"][evidence["requested_precision"]] = precision_evidence(path, spec)
        if spec["id"] == "second_kitti" and args.second_smoke:
            smoke = json.loads(args.second_smoke.read_text())
            valid = (smoke.get("pipeline") == "second" and smoke.get("dataset") == "kitti"
                     and smoke.get("precision") == "fp16" and smoke.get("backend") == "pytorch/spconv"
                     and smoke.get("checkpoint_sha256") == spec["checkpoint_sha256"]
                     and smoke.get("config_sha256") == spec["config_sha256"]
                     and smoke.get("openpcdet_commit") == OPENPCDET_COMMIT
                     and len(smoke.get("frames", [])) >= 3)
            for frame in smoke.get("frames", []):
                valid = valid and frame.get("status") == "passed"
                for stage in ("backbone_3d", "backbone_2d"):
                    features = frame.get("backbone_execution", {}).get(stage, {})
                    valid = valid and features.get("cuda") and features.get("dtype") == "torch.float16"
            row["precision"]["fp16"] = {"status": "passed" if valid else "blocked",
                "source": str(args.second_smoke), "source_sha256": sha256(args.second_smoke),
                "scope": "Native typed CUDA execution smoke, not tensor-core utilization or an accuracy result",
                "backend": "pytorch/spconv"}
        row["all_native_tiers_verified"] = all(p["status"] == "passed" for p in row["precision"].values())
        report["configs"].append(row)
    manifest = json.loads(args.study_manifest.read_text())
    splits = {}
    for name, expected in SPLIT_HASHES.items():
        path = Path("/opt/OpenPCDet/data/kitti/ImageSets") / (name + ".txt")
        if sha256(path) != expected or manifest["official_split_hashes"][name] != expected:
            raise ValueError("Official split provenance mismatch")
        splits[name] = path.read_text().split()
    pilot = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    validate_roles(manifest["roles"], splits["train"], splits["val"], pilot)
    integrity = verify_files(args.kitti, manifest["files"])
    availability_report = {name: availability(args.kitti, ids) for name, ids in manifest["roles"].items()}
    verified_paths = {item["path"] for item in manifest["files"]}
    selected = set(manifest["roles"]["sweep"]) | set(manifest["roles"]["calibration"])
    required = {p for frame in selected for p in
                frame_paths(frame)}
    report["kitti"] = {"source": str(args.study_manifest), "source_sha256": sha256(args.study_manifest),
                      "integrity": integrity, "availability": availability_report,
                      "selected_data_ready": integrity["status"] == "passed" and required <= verified_paths}
    report["nuscenes"] = {"root": str(args.nuscenes), "trainval_tables_present":
                         (args.nuscenes / "v1.0-trainval" / "sample.json").is_file(),
                         "ready": False, "reason": "Requires verified multi-sweep trainval inputs and per-config inference"}
    report["blockers"] = []
    for row in report["configs"]:
        if not row["artifacts_ready"]:
            report["blockers"].append(row["id"] + ": pinned model artifacts incomplete")
        if not row["all_native_tiers_verified"]:
            unknown = [p for p, value in row["precision"].items() if value["status"] != "passed"]
            report["blockers"].append(row["id"] + ": remaining precision checks " + ", ".join(unknown))
    for name, status in availability_report.items():
        if not status["complete"]:
            report["blockers"].append("KITTI " + name + ": " + str(status["missing_files"]) + " missing files")
    if not report["kitti"]["selected_data_ready"]:
        report["blockers"].append("KITTI selected-data manifest integrity/coverage incomplete")
    report["baseline_accuracy"] = {}
    for path in args.accuracy_evidence:
        evidence = json.loads(path.read_text())
        spec = next((x for x in CONFIGURATIONS if x["pipeline"] == evidence.get("pipeline")
                     and x["dataset"] == evidence.get("dataset")), None)
        if spec is None:
            raise ValueError("Unknown accuracy configuration")
        valid = (evidence.get("status") == "passed"
                 and evidence.get("manifest_sha256") == sha256(args.study_manifest)
                 and evidence.get("checkpoint_sha256") == spec["checkpoint_sha256"]
                 and evidence.get("config_sha256") == spec["config_sha256"]
                 and evidence.get("frames") == len(manifest["roles"]["full_validation"])
                 and evidence.get("backbone_precision") == "fp16"
                 and integrity["status"] == "passed"
                 and availability_report["full_validation"]["complete"]
                 and check_artifact(path.parent / "cache/predictions.pkl",
                                    evidence.get("prediction_sha256"))["status"] == "passed"
                 and check_artifact(path.parent / "cache/validation_infos.pkl",
                                    evidence.get("ground_truth_sha256"))["status"] == "passed"
                 and len(evidence.get("ap_r11_3d_strict", {})) == 3
                 and len(evidence.get("ap_r40", {})) > 0)
        if spec["id"] == "dsvt_kitti":
            execution = evidence.get("backbone_execution", {})
            valid = valid and verified_dsvt_fp16_execution(evidence, spec)
            dsvt_row = next(row for row in report["configs"] if row["id"] == spec["id"])
            if valid:
                dsvt_row["precision"]["fp16"] = {
                    "status": "passed", "source": str(path), "source_sha256": sha256(path),
                    "scope": "Full native KITTI accuracy with typed FP16 3D transformer/dense 2D CUDA features; VFE/head FP32",
                    "backend": "pytorch", "execution": execution}
                dsvt_row["all_native_tiers_verified"] = all(
                    tier["status"] == "passed" for tier in dsvt_row["precision"].values())
        report["baseline_accuracy"][spec["id"]] = {
            "status": "passed" if valid else "blocked", "source": str(path),
            "source_sha256": sha256(path), "frames": evidence.get("frames"),
            "precision": evidence.get("backbone_precision")}
    report["blockers"] = [item for item in report["blockers"]
                          if not item.startswith("dsvt_kitti: remaining precision checks ")]
    dsvt_row = next(row for row in report["configs"] if row["id"] == "dsvt_kitti")
    unknown = [tier for tier, status in dsvt_row["precision"].items() if status["status"] != "passed"]
    if unknown:
        report["blockers"].append("dsvt_kitti: remaining precision checks " + ", ".join(unknown))
    pending_accuracy = [spec["id"] for spec in CONFIGURATIONS
                        if report["baseline_accuracy"].get(spec["id"], {}).get("status") != "passed"]
    report["blockers"] += ["nuScenes authenticated dataset and inference unresolved",
                           "Full-validation FP16 baselines pending: " + ", ".join(pending_accuracy),
                           "Phase A review required before Phase B"]
    args.output.mkdir(parents=True)
    (args.output / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Phase A configuration inventory", "",
             "Current artifact verification and precision setup evidence; Phase B remains gated.", "",
             "| Configuration | Pinned artifacts | Verified native precision paths |", "|---|---|---|"]
    for row in report["configs"]:
        tiers = [p.upper() for p, value in row["precision"].items() if value["status"] == "passed"]
        lines.append(f"| {row['id']} | {'Pass' if row['artifacts_ready'] else 'Blocked'} | {', '.join(tiers) or 'None'} |")
    lines += ["", "Remaining prerequisites:", ""] + ["- " + item for item in report["blockers"]]
    lines += ["", "Full details: [inventory.json](inventory.json)."]
    (args.output / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"phase_b_ready": False, "blockers": report["blockers"]}, indent=2))


if __name__ == "__main__":
    main()
