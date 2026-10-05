"""Associate Phase B concern fixes with frozen setup evidence; never approve a sweep."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from src.data.kitti_manifest import sha256
from src.pipeline.precision_contract import checked_json
from src.pipeline.configurations import CONFIGURATIONS

BASE = Path("experiments/phase_b_setup")


def implementations(record):
    for filename, expected in record.get("implementation_sha256", {}).items():
        if sha256(Path(filename)) != expected:
            raise ValueError("Setup implementation changed: " + filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = {}
    def read(name, path):
        value, identity = checked_json(path)
        evidence[name] = identity
        return value
    contract = read("precision_contract", BASE / "2026-10-05-precision-contract-frozen/contract.json")
    operators = read("operators", BASE / "2026-10-05-operator-audit-frozen/operators.json")
    calibration = read("calibration_and_sparse_proof", BASE / "2026-10-05-prerequisite-recheck/review.json")
    smoke = read("ablation_smoke", BASE / "2026-10-05-contract-ablation-smoke-verified/run.json")
    instruments = read("instruments", BASE / "2026-10-05-contract-instruments/instrument_check.json")
    jitter = read("dsvt_repeatability", BASE / "2026-10-05-dsvt-repeatability-frozen/diagnosis.json")
    for value in (contract, operators, smoke, jitter):
        implementations(value)
    if (operators["status"] != "passed" or len(operators["configurations"]) != 4
            or any(len(c["frames"]) != 3 or c["status"] != "passed" for c in operators["configurations"])):
        raise ValueError("Four real training operator inventories required")
    if (smoke["status"] != "passed" or smoke["study_results"] or len(smoke["checks"]) != 22
            or any(not c["native_forward_equivalent"] or not c["isolated_nms_equivalent"]
                   or "postprocessing_workload" not in c for c in smoke["checks"])):
        raise ValueError("Complete supported-path ablation smoke missing")
    for check in smoke["checks"]:
        if check["configuration"] == "dsvt_kitti" and not check["numerical_check"]["encoder_override_removed"]:
            raise ValueError("DSVT diagnostic override was not removed")
    if calibration["status"] != "passed" or calibration["phase_b_ready"]:
        raise ValueError("Frozen calibration/native sparse review changed")
    if (instruments["status"] not in ("passed", "passed_with_gap")
            or instruments["energy"]["summary"]["samples"] != 200):
        raise ValueError("Instrument sanity incomplete")
    for key in ("perf", "ncu"):
        path = Path(instruments[key]["output"])
        evidence[key + "_counters"] = {"path": str(path), "sha256": sha256(path)}
    if jitter["status"] != "passed" or not jitter["fixed_encoder_native_vs_staged"]["membership_identical"]:
        raise ValueError("Encoder isolation experiment incomplete")
    if any(jitter["fixed_encoder_native_vs_staged"][key] != 0 for key in ("pred_boxes", "pred_scores")):
        raise ValueError("Fixed encoder did not isolate observed difference")
    accuracy = []
    inv, _ = checked_json(contract["inventory"]["path"], contract["inventory"]["sha256"])
    completion = read("native_accuracy_completion",
        Path("experiments/phase_a_setup/2026-10-04-native-full-validation/completion_review.json"))
    for job in completion["jobs"]:
        record, identity = checked_json(job["accuracy"], completion["accuracy_sha256"][job["accuracy"]])
        if record["status"] != "passed" or record["frames"] != (3769 if job["dataset"] == "kitti" else 6019):
            raise ValueError("Final native accuracy incomplete")
        spec = next(spec for spec in CONFIGURATIONS
                    if spec["pipeline"] == job["pipeline"] and spec["dataset"] == job["dataset"])
        support = next(c for c in inv["configs"] if c["id"] == spec["id"])["precision"][job["precision"]]
        if (record["backbone_precision"] != job["precision"]
                or record["checkpoint_sha256"] != spec["checkpoint_sha256"]
                or record["config_sha256"] != spec["config_sha256"]
                or record["engine_sha256"] != support["engine"]["expected_sha256"]
                or record["engine_evidence_sha256"] != support["source_sha256"]):
            raise ValueError("Accuracy differs from the validated execution implementation")
        if sha256(Path(job["results"])) != job["results_sha256"]:
            raise ValueError("Final accuracy ResultRows changed")
        accuracy.append({"configuration": "pointpillars_" + job["dataset"], "precision": job["precision"],
                         "frames": record["frames"], "evidence": identity,
                         "metric": "KITTI Car moderate strict 3D AP_R11 (%)" if job["dataset"] == "kitti"
                                   else "nuScenes native mAP / NDS (%)",
                         "value": record["ap_r11_3d_strict"]["Car"]["moderate"] if job["dataset"] == "kitti"
                                  else {"mAP": record["map_metric"], "NDS": record["nds"]},
                         "full_KITTI_R40_retained": "ap_r40" in record if job["dataset"] == "kitti" else None})
    inv, _ = checked_json(contract["inventory"]["path"], contract["inventory"]["sha256"])
    for spec in CONFIGURATIONS:
        if spec["pipeline"] == "pointpillars":
            continue
        row = next(c for c in inv["configs"] if c["id"] == spec["id"])
        path = row["precision"]["fp16"]["source"]
        record, identity = checked_json(path, row["precision"]["fp16"]["source_sha256"])
        if record["status"] != "passed" or record["completed_inference_frames"] != 3769:
            raise ValueError("Sparse/transformer FP16 baseline incomplete")
        accuracy.append({"configuration": spec["id"], "precision": "fp16", "frames": 3769,
                         "evidence": identity, "metric": "KITTI Car moderate strict 3D AP_R11 (%)",
                         "value": record["ap_r11_3d_strict"]["Car"]["moderate"]})
    path = Path("experiments/phase_a_setup/2026-10-04-dsvt-kitti-bf16-evaluated/accuracy.json")
    previous, _ = checked_json(Path("experiments/phase_a_setup/2026-10-04-native-precision-review/review.json"))
    record, identity = checked_json(path, previous["dsvt_bf16"]["source_sha256"])
    if record["status"] != "passed" or record["completed_inference_frames"] != 3769:
        raise ValueError("DSVT BF16 accuracy incomplete")
    accuracy.append({"configuration": "dsvt_kitti", "precision": "bf16", "frames": 3769,
                     "evidence": identity, "metric": "KITTI Car moderate strict 3D AP_R11 (%)",
                     "value": record["ap_r11_3d_strict"]["Car"]["moderate"]})
    test_path = BASE / "2026-10-05-full-tests.txt"
    tests = test_path.read_text()
    if "97 passed" not in tests or "failed," in tests:
        raise ValueError("Required full test run did not pass")
    evidence["tests"] = {"path": str(test_path), "sha256": sha256(test_path)}
    missing = [{"configuration": c["configuration"], "precision": c["precision"]}
               for c in contract["cells"] if not c["execution_validated"]]
    if len(missing) != 13 or contract["execution_validated_cells"] != 11:
        raise ValueError("Unexpected native support change requires a new review")
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "status": "setup_fixes_verified_phase_b_blocked", "phase_b_ready": False,
              "scope_change_authorized": False, "study_results": False, "observations": "not evaluated",
              "evidence": evidence, "missing_implementations": missing,
              "accuracy": accuracy, "operator_module_counts": {
                  c["configuration"]: c["weighted_module_entries"] for c in operators["configurations"]},
              "verified_execution_cells": 11, "reviewed_measurement_contract_cells": 0,
              "ablation_checks": len(smoke["checks"]), "tests_passed": 97,
              "perf_gaps": instruments["perf"]["unavailable"],
              "required_review": "Native FP4 unavailable for complete CNN backbones in the selected backend; "
                                 "retain six-tier engineering or explicitly revise scope. "
                                 "Fallback/normalization/accumulator policies also require review.",
              "implementation_sha256": {str(Path(__file__).relative_to(Path.cwd())): sha256(Path(__file__))}}
    args.output.mkdir(parents=True)
    (args.output / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Phase B concerns: sequential implementation review", "",
        "**Phase B is not complete.** All 24 cells remain required; 11 have validated execution paths, "
        "13 remain unimplemented/unverified, and no complete reviewed measurement contract exists yet.", "",
        "| Recommendation | Work verified now | Remaining work |",
        "|---|---|---|",
        "| 1. Precision definitions | Contract records W/A/accumulator/scales, functional operations and fallbacks; measurement/profiler gates require a reviewed full-grid contract | Associate complete native instruction/accumulator evidence and review comparison policy |",
        "| 2. Backend feasibility/integration | Four actual operator inventories on three training frames each; compiler/calibration/native sparse proof rechecked | Finish the 13 missing complete implementations; single-layer and partial sparse proofs are insufficient |",
        "| 3. Accuracy integrity | Existing 11 complete native accuracy evaluations associated; two failed calibration alternatives retained | Evaluate every newly completed path; no held-out tuning or automatic QAT/retraining |",
        "| 4. Deployment correctness | 22 supported-path native/staged/ablation/NMS smoke checks pass; DSVT encoder cause isolated and diagnostic hook cleanup verified | Verify every new implementation and matched FP16 backend; retain real conversion/packing costs |",
        "| 5. Timing/energy | N=200 NVML + package RAPL sanity passes; raw median/p95 checks, energy hashes, GPU competition checks, order seed and clock/temperature logs added | Collect controlled complete sweeps after gates pass; repeat paired runs for uncertainty |",
        "| 6. Mechanistic profiling | Separate perf/ncu instrument checks pass with an explicit LLC-load-misses gap | Collect actual per-tier steady-state backbone/CPU counters and interpret T5 |",
        "| 7. Observations/artifacts | Full-grid/native evidence guards and source/data/sample checks implemented | E1–E4 and F1/F2/T2/T5 need the complete measured study; no substitute figures generated |",
        "", "## Verified evidence", "",
        "- 97 tests passed in Docker with GPU access.",
        "- 12 real training-frame operator audits, covering all four configurations.",
        "- 22 ablation smoke checks: two frozen frames in each of the 11 supported cells.",
        "- NMS score-filter/top-k workload is recorded outside the timed path.",
        "- Exact nuScenes shard LiDAR/sweep dependencies and scene tables are hashed; "
        "unrelated inputs are not repeatedly rehashed per tier.",
        "- GPU/RAPL energy and primary CPU/GPU counters work; LLC-load-misses remains unavailable.",
        "", "## DSVT correction", "",
        "An independent-forward score mismatch exposed sampling-dependent tolerance in the previous check. "
        "The isolation experiment found nonzero FP32 encoder variation, while identical encoder features "
        "produced exactly matching native and staged predictions. The corrected check keeps the original "
        "native stability ceilings, uses strict prediction tolerances on identical recorded encoder outputs, "
        "checks prepared points/voxel coordinates exactly, and removes the temporary hook in finally. "
        "Production inference and timing run the original encoder.",
        "", "## Native support still missing", "",
    ]
    for cell in missing:
        lines.append("- " + cell["configuration"] + " / " + cell["precision"])
    lines.extend([
        "", "## Decision required", "",
        "The original six-tier target is preserved. Continuing complete FP4/INT4 CNN/sparse/transformer "
        "backend engineering is substantial work with uncertain feasibility. Alternatively, explicitly "
        "revise the study to supported native paths, retain all four controls, disclose missing cells, "
        "and mark unsupported FP4 E1/E2 tests untestable. That alternative narrows the original claims "
        "and requires a scope decision; this implementation has not chosen it.",
        "", "AGENTS.md requires review when native FP4 support is unavailable for a backbone. "
        "No detector training, full performance sweep, Phase C work, new figures, or observation claims were started.",
        "", "## Reproduce", "",
        "Use bmq:sparse-int8 with GPU access, repository mounted at /workspace, and that working directory. "
        "Run python -m scripts.audit_backbone_operators --output NEW_OPERATOR_DIR and "
        "python -m scripts.audit_precision_contract --output NEW_CONTRACT_DIR. "
        "Run python -m scripts.run_phase_b --inventory "
        "experiments/phase_a_setup/2026-10-04-native-validated-inventory/inventory.json "
        "--smoke --frames 2 --output NEW_SMOKE_DIR. "
        "The instrument sanity requires SYS_ADMIN/PERFMON capabilities, seccomp=unconfined, and "
        "/sys/devices/virtual/powercap mounted read-only at /host-powercap. "
        "Run python -m scripts.verify_phase_b_instruments --output NEW_INSTRUMENT_DIR. "
        "Run python -m pytest -q and python -m scripts.review_phase_b_concerns --output NEW_REVIEW_DIR. "
        "Review defaults reference the frozen evidence paths listed in review.json.",
        "",
    ])
    (args.output / "README.md").write_text("\n".join(lines))
    print(json.dumps({"status": report["status"], "tests": 97, "ablation_checks": 22,
                      "execution_cells": 11, "missing_cells": 13, "phase_b_ready": False}, indent=2))


if __name__ == "__main__":
    main()
