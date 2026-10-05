"""Verify bounded calibration/compiler evidence without changing Phase B gates."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from scripts.diagnose_int8_calibration import diagnostic_ids
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.study_engines import verified_study_engine

BASE = Path("experiments/phase_a_setup")


def verify_implementations(record):
    for filename, expected in record["implementation_sha256"].items():
        if sha256(Path(filename)) != expected:
            raise ValueError("Implementation changed: " + filename)


def build_review():
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "phase_b_ready": False, "scope_change_authorized": False,
              "study_observations_generated": False, "calibration": []}
    for dataset in ("kitti", "nuscenes"):
        spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_" + dataset)
        manifest_path = BASE / ("2026-10-03-kitti-full" if dataset == "kitti" else "2026-10-04-nuscenes-prepared") / "data_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        row = {"dataset": dataset, "relative_feature_l2": {}, "evidence": []}
        for method in ("minmax", "explicit_absmax"):
            path = BASE / ("2026-10-05-int8-frozen-" + dataset + "-" + method) / "diagnosis.json"
            record = json.loads(path.read_text())
            verify_implementations(record)
            if record["status"] != "passed" or record["validation_feedback_used"] or record["diagnostic_frame_ids"] != diagnostic_ids(manifest):
                raise ValueError("Incomplete/leaked training diagnosis")
            if [x["frame"] for x in record["calibration_inputs"]] != manifest["roles"]["calibration"]:
                raise ValueError("Calibration identities changed")
            if [x["frame"] for x in record["frames"]] != diagnostic_ids(manifest):
                raise ValueError("Diagnostic identities changed")
            means = {m: statistics.mean(x["engines"][m]["relative_l2_vs_fp32"] for x in record["frames"])
                     for m in ("fp16", "entropy", method)}
            if means != record["mean_relative_l2"]:
                raise ValueError("Training feature summary changed")
            selected = method if means[method] < means["entropy"] else "entropy"
            if record["selected_method"] != selected:
                raise ValueError("Training selection rule violated")
            selected_path = Path(record["selected_engine_evidence"])
            if sha256(selected_path) != record["selected_engine_evidence_sha256"]:
                raise ValueError("Selected engine evidence changed")
            verified_study_engine(selected_path, spec, manifest_path, "int8")
            verified_study_engine(path.parent / method / "int8" / "precision.json", spec, manifest_path, "int8")
            row["relative_feature_l2"].update(means)
            row["evidence"].append({"path": str(path), "sha256": sha256(path), "selected_method": selected})
            row["mean_calibration_input_zero_fraction"] = statistics.mean(x["zero_fraction"] for x in record["calibration_inputs"])
        original = BASE / "2026-10-04-native-full-validation" / (dataset + "_int8") / "accuracy.json"
        accuracy = json.loads(original.read_text())
        if accuracy["status"] != "passed":
            raise ValueError("Original native accuracy incomplete")
        row["original_full_validation"] = {"path": str(original), "sha256": sha256(original),
            "frames": accuracy["frames"], "accuracy": accuracy["ap_r11_3d_strict"]["Car"]["moderate"] if dataset == "kitti" else accuracy["map_metric"]}
        report["calibration"].append(row)
    proof_dir = BASE / "2026-10-05-second-int8-native-proof"
    capture_path = proof_dir / "kernel_capture.json"
    capture = json.loads(capture_path.read_text())
    probe_path = proof_dir / capture["source"]
    probe = json.loads(probe_path.read_text())
    verify_implementations(probe)
    if sha256(probe_path) != capture["source_sha256"] or probe["status"] != "passed" or not capture["every_site_executed"] or capture.get("profiler_warmup_calls") != 10:
        raise ValueError("Sparse INT8 execution proof changed")
    for name, key in (("native_instructions.txt", "instructions_sha256"),
                      ("cache/" + capture["report_file"], "report_sha256"),
                      ("cache/" + capture["source_page_file"], "source_page_sha256"),
                      ("cache/" + capture["counter_csv_file"], "counter_csv_sha256")):
        if sha256(proof_dir / name) != capture[key]:
            raise ValueError("Native profiler artifact changed")
    integrated_path = BASE / "2026-10-05-second-sparse-int8-aligned" / "integration.json"
    integrated = json.loads(integrated_path.read_text())
    verify_implementations(integrated)
    if integrated["status"] != "passed" or integrated["native_backbone_precision_verified"]:
        raise ValueError("Sparse prototype must retain its partial-coverage limit")
    if integrated["native_sparse_layer_count"] != 9 or integrated["total_sparse_layer_count"] != 12:
        raise ValueError("Unexpected sparse coverage")
    for frame in integrated["frames"]:
        if frame["status"] != "passed" or not frame["finite_predictions"] or len(frame["layers"]) != 9:
            raise ValueError("Incomplete integrated sparse check")
        for values in frame["layers"].values():
            if not values["cuda"] or values["weighted_input_dtype"] != "torch.qint8" or values["weighted_weight_dtype"] != "torch.qint8" or values["max_quantization_steps_vs_reference"] > 2.01:
                raise ValueError("Invalid sparse arithmetic check")
    report["second_int8"] = {"compiler": probe["compiler"], "native_instruction": capture["sass_instruction"],
        "instruction_sites": capture["static_int8_instruction_sites"], "executed": True,
        "capture": {"path": str(capture_path), "sha256": sha256(capture_path)},
        "integration": {"path": str(integrated_path), "sha256": sha256(integrated_path)},
        "native_sparse_layers": 9, "total_sparse_layers": 12, "study_ready": False,
        "feature_relative_l2": [x["backbone_relative_l2_vs_fp32"] for x in integrated["frames"]],
        "limit": "Three sparse layers and all dense layers remain FP32; no INT8 AP or speedup."}
    inventory_path = BASE / "2026-10-04-native-validated-inventory" / "inventory.json"
    inventory = json.loads(inventory_path.read_text())
    if inventory["phase_b_ready"]:
        raise ValueError("Unexpected Phase B readiness change")
    report["inventory_source"] = {"path": str(inventory_path), "sha256": sha256(inventory_path)}
    report["verified_native_tiers"] = {x["id"]: [tier for tier, value in x["precision"].items() if value["status"] == "passed"]
                                      for x in inventory["configs"]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = build_review()
    args.output.mkdir(parents=True)
    (args.output / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "phase_b_ready": report["phase_b_ready"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
