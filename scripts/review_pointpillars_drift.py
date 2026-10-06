"""Freeze training-only drift evidence and preserve all existing study gates."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import torch
from scripts.diagnose_int8_calibration import diagnostic_ids
from scripts.review_pointpillars_gemm_backend import verified
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.quantization_diagnostics import reference_trace, feature_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tests", type=Path, required=True)
    args = p.parse_args()
    if (args.output / "review.json").exists():
        raise FileExistsError(args.output / "review.json")
    args.output.mkdir(parents=True, exist_ok=True)
    match = re.search(r"(\d+) passed", args.tests.read_text())
    if match is None or any(word in args.tests.read_text() for word in ("FAILURES", "ERRORS")):
        raise ValueError("Passing full regression log required")
    torch.set_num_threads(1)
    torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    record = {"status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "study_results": False, "phase_b_ready": False, "recipe_selected": False,
              "validation_feedback_used": False, "configs": {},
              "linked_evidence_sha256": {},
              "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__))},
              "tests": {"path": str(args.tests), "sha256": sha256(args.tests), "passed": int(match[1])}}
    prior_review = Path("experiments/phase_a_setup/2026-10-05-pp-gemm-review/review.json")
    previous = verified(prior_review)
    record["linked_evidence_sha256"][str(prior_review)] = sha256(prior_review)
    # This also checks that every previously linked accuracy/instruction record
    # still has its reviewed SHA. No held-out result chooses this diagnostic.
    for name, expected in previous["linked_evidence_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError("Existing native evidence changed")
    second_family = Path("experiments/phase_a_setup/2026-10-05-second-registered-family/family.json")
    verified(second_family)
    record["linked_evidence_sha256"][str(second_family)] = sha256(second_family)
    all_rows, fields = [], None
    for dataset in ("kitti", "nuscenes"):
        path = Path("experiments/phase_a_setup/2026-10-06-pp-" + dataset + "-int8-drift/diagnosis.json")
        diagnostic = verified(path)
        record["linked_evidence_sha256"][str(path)] = sha256(path)
        manifest_path = Path(diagnostic["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        ids = diagnostic_ids(manifest)
        if (diagnostic["dataset"] != dataset or diagnostic["pipeline"] != "pointpillars"
                or diagnostic["validation_feedback_used"] or diagnostic["recipe_selected"]
                or diagnostic["diagnostic_frame_ids"] != ids
                or [r["frame"] for r in diagnostic["frames"]] != ids
                or diagnostic["manifest_sha256"] != sha256(manifest_path)
                or diagnostic["input_integrity"]["status"] != "passed"
                or not diagnostic["full_fp32_substitution_exact"]
                or not diagnostic["manual_trace_matches_production"]):
            raise ValueError("Complete disjoint training diagnostic required")
        for link, field in (("setup_path", "setup_sha256"), ("prior_diagnostic_path", "prior_diagnostic_sha256")):
            if sha256(Path(diagnostic[link])) != diagnostic[field]:
                raise ValueError("Frozen diagnostic dependency changed")
        for component, metrics in diagnostic["summary"].items():
            for metric, stats in metrics.items():
                values = [r["comparisons"][component][metric] for r in diagnostic["frames"]
                          if r["comparisons"][component][metric] is not None]
                if stats["count"] != len(values) or (values and (
                        stats["mean"] != statistics.mean(values) or stats["std"] != statistics.pstdev(values))):
                    raise ValueError("Diagnostic summary disagrees with per-frame evidence")
        csv_path = Path(diagnostic["csv_path"])
        if sha256(csv_path) != diagnostic["csv_sha256"]:
            raise ValueError("Diagnostic CSV changed")
        with csv_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            if fields is not None and fields != reader.fieldnames:
                raise ValueError("Diagnostic CSV schema mismatch")
            fields = reader.fieldnames
        if len(rows) != len(ids) * len(diagnostic["summary"]) or any(
                row["pipeline"] != "pointpillars" or row["dataset"] != dataset
                or row["frame_role"] != "training_diagnostic" for row in rows):
            raise ValueError("Complete tagged diagnostic CSV required")
        all_rows.extend(rows)
        # Independent check against original OpenPCDet forward, including its
        # actual dictionary protocol, on identical frozen encoded inputs.
        spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_" + dataset)
        original = (PointPillarsPilot(Path("data/kitti").resolve(), (Path("weights") / spec["checkpoint"]).resolve())
                    if dataset == "kitti" else PointPillarsNuScenes(manifest_path, "fp32"))
        for hook in getattr(original, "validation_hooks", ()):
            hook.remove()
        original.validation_hooks = []
        production_checks = []
        with torch.inference_mode():
            for frame in ids[:2]:
                raw = original.load_frame(frame) if dataset == "kitti" else original.load_training_frame(frame)
                batch = original.pfn(original.pillarize(raw))
                value = batch["spatial_features"].float()
                trace = reference_trace(original.model.backbone_2d, value)
                output = original.model.backbone_2d(dict(batch))["spatial_features_2d"]
                torch.testing.assert_close(trace["output"], output, rtol=0, atol=0)
                production_checks.append({"frame": frame, "reference_trace_matches_original_forward_exactly": True,
                                          "metrics": feature_metrics(trace["output"], output)})
        summary = diagnostic["summary"]
        native = summary["int8/final"]["relative_l2"]["mean"]
        selected = {name: summary[name]["relative_l2"] for name in (
            "fp16/final", "int8/final", "control/fp32_block_0", "control/fp32_all_blocks",
            "control/fp32_all_branches", "historical_mixed_int8/final")}
        record["configs"]["pointpillars_" + dataset] = {
            "training_frames": len(ids), "relative_l2": selected,
            "fp32_block_0_error_reduction_fraction": 1 - selected["control/fp32_block_0"]["mean"] / native,
            "fp32_all_blocks_error_reduction_fraction": 1 - selected["control/fp32_all_blocks"]["mean"] / native,
            "fp32_all_branches_error_reduction_fraction": 1 - selected["control/fp32_all_branches"]["mean"] / native,
            "reference_production_checks": production_checks,
            "diagnosis_seconds": diagnostic["elapsed_seconds"]}
    merged = Path("results/csvs/phase_a_pointpillars_training_feature_drift.csv")
    if merged.exists():
        raise FileExistsError(merged)
    with merged.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    record.update(status="passed", merged_csv={"path": str(merged), "sha256": sha256(merged), "rows": len(all_rows)},
                  original_native_evidence_preserved=True, registered_second_source_hashes_preserved=True,
                  registered_execution_paths=12, required_cells=24, reviewed_measurement_contracts=0,
                  limitations=[
                      "Features are a training diagnostic, not AP, NDS, latency or an E1-E4 observation",
                      "FP32 substitutions are debugging controls; never deployed or claimed as native INT8",
                      "Substitutions keep all frozen downstream quantizers; effects can interact",
                      "No individual internal convolution/quantizer or correction recipe has yet been isolated",
                      "nuScenes downsampling branch has additional substantial local drift",
                      "Historical mixed path differs in partitioning/calibration; not a deconvolution-only comparison",
                      "No quality acceptance threshold, detector retraining, new figure or scope change"])
    (args.output / "review.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    lines = ["# PointPillars native INT8 training diagnosis", "",
             "The next diagnostic is complete on the same 32 previously frozen, non-calibration training frames per dataset. Original FP32 features, matched FP16, native INT8 and fixed FP32 substitution controls use identical encoded inputs. Convolution-block drift is the main contributor to final feature error; nuScenes also has substantial local error in its downsampling branch. GEMM upsampling alone does not explain the severe regression.", "",
             "Feature relative L2 versus original FP32, mean ± population standard deviation over 32 training frames (lower is closer):", "",
             "| Debugging path | KITTI | nuScenes |", "|---|---:|---:|"]
    for name, label in (
        ("fp16/final", "Matched FP16"),
        ("int8/final", "Native INT8"),
        ("control/fp32_block_0", "INT8 with first block replaced by FP32"),
        ("control/fp32_all_blocks", "INT8 with all blocks replaced by FP32"),
        ("control/fp32_all_branches", "INT8 with all branches replaced by FP32"),
        ("historical_mixed_int8/final", "Historical mixed INT8/FP16 (context)")):
        values = [record["configs"]["pointpillars_" + dataset]["relative_l2"][name] for dataset in ("kitti", "nuscenes")]
        lines.append("| " + label + " | " + " | ".join(f"{v['mean']:.6f} ± {v['std']:.6f}" for v in values) + " |")
    lines += ["",
        "The first-block substitution reduces final feature error by "
        + " / ".join(f"{100 * record['configs']['pointpillars_' + d]['fp32_block_0_error_reduction_fraction']:.2f}%" for d in ("kitti", "nuscenes"))
        + " (KITTI / nuScenes). Replacing all blocks reduces it by "
        + " / ".join(f"{100 * record['configs']['pointpillars_' + d]['fp32_all_blocks_error_reduction_fraction']:.2f}%" for d in ("kitti", "nuscenes"))
        + ". Replacing all branches reduces it by "
        + " / ".join(f"{100 * record['configs']['pointpillars_' + d]['fp32_all_branches_error_reduction_fraction']:.2f}%" for d in ("kitti", "nuscenes")) + ".",
        "",
        "Same-input INT8 block errors (0/1/2): KITTI 0.319/0.269/0.261; nuScenes 0.309/0.580/0.476. Local post-BN/ReLU GEMM branch errors are 0.072/0.013/0.010 for KITTI and 0.029/0.027 for nuScenes. nuScenes branch zero is a separately compiled Conv2d, with local error 0.314. Every single-block/branch control, pre-BN/BN comparison and per-frame metric is retained in the linked diagnoses. The full FP32 control is exact; original OpenPCDet dictionary forward independently matches the diagnostic reference on two training frames per dataset. Candidate manual traces exactly match production forward on the first frozen diagnostic frame per dataset/tier.",
        "",
        "GEMM inputs show effectively zero clipping on these frames, while 2.75–6.75% of nonzero inputs round to zero depending on branch. This does not measure internal TensorRT activation quantizers and does not establish that any calibration recipe will recover detection accuracy. Fixed downstream scales remain unchanged during substitutions, so controls include interactions and distribution changes.",
        "",
        "Next accuracy investigation: inspect the first convolution block's internal activation quantizers and per-layer errors using the existing frozen training roles, then nuScenes' downsampling branch and later blocks. Compare any proposed calibration correction on training features before freezing a new candidate. Prior min/max and absmax trials did not improve the earlier family; do not repeat them blindly or select a remedy from held-out AP. Preserve the existing native INT8 candidate as a valid implementation with poor accuracy. FP32 controls are never installed as production fallbacks.",
        "",
        f"All {record['tests']['passed']} regressions pass. Existing PointPillars setup/instruction/full-validation SHA links and registered SECOND source hashes are unchanged. Registered execution availability remains 12/24, reviewed contracts 0/24; Phase A/A5 and Phase B remain gated. BF16/FP8 weighted gaps, twelve unavailable precision cells, matched-family integration and formal review remain.",
        "",
        "Artifacts: [review](review.json), [KITTI diagnosis](../2026-10-06-pp-kitti-int8-drift/diagnosis.json), [nuScenes diagnosis](../2026-10-06-pp-nuscenes-int8-drift/diagnosis.json), [combined diagnostic CSV](../../../results/csvs/phase_a_pointpillars_training_feature_drift.csv), [tests](full-tests.txt). This is prerequisite debugging evidence, so feature error is not placed in ResultRow detection-accuracy fields and no publication figure is added outside FIGURES.md.",
        "",
        "Reproduce in bmq:sparse-int8 with the repository at /workspace, using fresh output directories:",
        "",
        "    python -m scripts.diagnose_pointpillars_gemm_drift --dataset kitti --output NEW_KITTI_DIAGNOSIS",
        "    python -m scripts.diagnose_pointpillars_gemm_drift --dataset nuscenes --output NEW_NUSCENES_DIAGNOSIS",
        "    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m pytest -q tests",
        "",
        "The review uses the canonical snapshots above and refuses to replace its review or combined CSV. No dataset, weights, engines or calibration arrays are committed.",
        ""]
    (args.output / "README.md").write_text("\n".join(lines))
    print(json.dumps({"status": "passed", "csv_rows": len(all_rows), "tests": record["tests"]["passed"]}), flush=True)


if __name__ == "__main__":
    main()
