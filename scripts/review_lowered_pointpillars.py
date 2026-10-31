"""Cross-check the frozen W3 lowered PointPillars families before registration.

Re-verifies every linked digest and requires: complete 19-operator coverage per
tier, restored-operand agreement, deployed stage checks, executed native
arithmetic at every setup operator, and complete full-validation accuracy.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from src.data.kitti_manifest import sha256

ROOT = Path("experiments/phase_a_setup")
FRAMES = {"kitti": 3769, "nuscenes": 6019}
OPCODES = {"fp16": "HMMA.16816.F32", "fp4": "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X"}


def load(path, expected=None):
    path = Path(path)
    if expected is not None and sha256(path) != expected:
        raise ValueError("Linked evidence changed: " + str(path))
    record = json.loads(path.read_text())
    if record.get("status") != "passed":
        raise ValueError("Unpassed evidence: " + str(path))
    return record


def review(dataset):
    setup_path = ROOT / ("2026-10-30-pp-" + dataset + "-lowered-family/setup.json")
    setup, setup_sha = load(setup_path), sha256(setup_path)
    if (setup["kind"] != "lowered_matched_family" or setup["precisions"] != ["fp16", "fp4"]
            or setup["weighted_operators_per_tier"] != 19 or setup["weighted_fallbacks"]):
        raise ValueError("Complete lowered FP16/FP4 setup required")
    for name, expected in {**setup["implementation_sha256"], **setup["linked_evidence_sha256"]}.items():
        if sha256(Path(name)) != expected:
            raise ValueError("Setup source changed: " + name)
    tiers = {}
    for tier in setup["precisions"]:
        reference = setup["reference_checks"][tier]
        operators = {op["name"] for op in reference["operators"]}
        if (reference["status"] != "passed" or len(operators) != 19
                or reference["max_rel_l2"] > reference["threshold_rel_l2"]):
            raise ValueError("Restored-operand agreement incomplete: " + tier)
        checks = setup["pipeline_checks"][tier]
        if len(checks) < 2 or any(c["status"] != "passed" or not c["diagnostic_hooks_removed"] for c in checks):
            raise ValueError("Deployed stage checks incomplete: " + tier)
        proof_path = ROOT / ("2026-10-30-pp-" + dataset + "-lowered-instructions") / (dataset + "-" + tier) / "proof.json"
        proof = load(proof_path)
        kernels = proof["kernels"]
        if (proof["setup_sha256"] != setup_sha or proof["precision"] != tier
                or proof["native_weighted_kernel_count"] != 19 or proof["weighted_fallbacks"]
                or {k["logical_operator"] for k in kernels} != operators
                or any(k["native_instruction_variants"] != [OPCODES[tier]] or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Executed native arithmetic incomplete: " + tier)
        for artifact in proof["artifacts"].values():
            if sha256(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("Proof artifact changed: " + artifact["path"])
        tiers[tier] = {"operators": 19, "max_rel_l2_vs_restored_operands": reference["max_rel_l2"],
            "max_rel_l2_vs_fp32_output_reference": reference["max_rel_l2_vs_fp32_output_reference"],
            "gemm_output_dtype": reference["gemm_output_dtype"], "stage_check_frames": len(checks),
            "executed_opcode": OPCODES[tier],
            "native_instruction_execution_sum": sum(k["native_instruction_execution_sum"] for k in kernels),
            "proof": {"path": str(proof_path), "sha256": sha256(proof_path)}}
    accuracy_path = ROOT / ("2026-10-30-pp-" + dataset + "-lowered-accuracy/accuracy.json")
    accuracy = load(accuracy_path)
    if (accuracy["setup_sha256"] != setup_sha or accuracy["frames"] != FRAMES[dataset]
            or set(accuracy["tiers"]) != {"fp16", "fp4"}
            or any(t["status"] != "passed" or t["completed_inference_frames"] != FRAMES[dataset]
                   for t in accuracy["tiers"].values())
            or sha256(accuracy_path.parent / "results.csv") != accuracy["results_sha256"]):
        raise ValueError("Full-validation accuracy incomplete")
    for tier, row in accuracy["tiers"].items():
        tiers[tier]["full_accuracy"] = ({"Car_moderate_3d_AP_R11_percent": row["ap_r11_3d_strict"]["Car"]["moderate"]}
            if dataset == "kitti" else {"mAP_percent": row["map_metric"], "NDS_percent": row["nds"]})
    return {"setup": {"path": str(setup_path), "sha256": setup_sha},
            "accuracy": {"path": str(accuracy_path), "sha256": sha256(accuracy_path)},
            "validation_frames": FRAMES[dataset], "tiers": tiers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=Path, required=True, help="Full regression log")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = re.search(r"(\d+) passed, (\d+) warnings", args.tests.read_text())
    if summary is None or re.search(r"\b(failed|error)", args.tests.read_text().splitlines()[-1]):
        raise ValueError("Passing full regression log required")
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "kind": "lowered_pointpillars_family_review",
        "configurations": {"pointpillars_" + d: review(d) for d in ("kitti", "nuscenes")},
        "regression_tests": {"passed": int(summary.group(1)), "warnings": int(summary.group(2)),
                             "log": {"path": str(args.tests), "sha256": sha256(args.tests)}},
        "comparison_policy": "FP4 compares only against this family's lowered FP16 (decision D1)",
        "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__))},
        "reviewed_measurement_contract_cells": 0, "phase_b_ready": False, "study_results": False,
        "latency": "not benchmarked"}
    args.output.parent.mkdir(parents=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "configurations": list(record["configurations"])}), flush=True)


if __name__ == "__main__":
    main()
