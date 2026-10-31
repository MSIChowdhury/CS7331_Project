"""Cross-check a frozen lowered KITTI raw-frame family (W4 SECOND, W5 DSVT) before registration.

Re-verifies every linked digest and requires: complete coverage per tier,
restored-operand agreement, deployed stage checks, the expected executed
opcode at every setup operator, and complete full-validation accuracy.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from scripts.review_lowered_pointpillars import load
from src.data.kitti_manifest import sha256
from src.pipeline.lowered_kitti_backends import RULES, VALIDATION_FRAMES

OPCODES = {"fp16": "HMMA.16816.F32", "bf16": "HMMA.16816.F32.BF16", "fp8": "QMMA.16832.F32.E4M3.E4M3",
           "fp4": "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X"}


def review(configuration, setup_path, proofs_root, accuracy_path):
    rule = RULES[configuration]
    setup, setup_sha = load(setup_path), sha256(setup_path)
    if (setup["kind"] != "lowered_matched_family" or setup["configuration"] != configuration
            or setup["precisions"] != rule["precisions"] or setup["weighted_operators_per_tier"] != rule["operators"]
            or setup["weighted_fallbacks"]):
        raise ValueError("Complete lowered setup required")
    for name, expected in {**setup["implementation_sha256"], **setup["linked_evidence_sha256"]}.items():
        if sha256(Path(name)) != expected:
            raise ValueError("Setup source changed: " + name)
    tiers = {}
    for tier in setup["precisions"]:
        reference = setup["reference_checks"][tier]
        operators = {op["name"] for op in reference["operators"]}
        if (reference["status"] != "passed" or len(operators) != rule["operators"]
                or reference["max_rel_l2"] > reference["threshold_rel_l2"]):
            raise ValueError("Restored-operand agreement incomplete: " + tier)
        checks = setup["pipeline_checks"][tier]
        if len(checks) < 2 or any(c["status"] != "passed" or not c["diagnostic_hooks_removed"] for c in checks):
            raise ValueError("Deployed stage checks incomplete: " + tier)
        proof_path = proofs_root / ("kitti-" + tier) / "proof.json"
        proof = load(proof_path)
        kernels = proof["kernels"]
        # INT8 GEMMs may mix Tensor Core IMMA variants; every other tier has one opcode.
        allowed = (lambda v: all(o.startswith("IMMA.") for o in v)) if tier == "int8" else (lambda v: v == [OPCODES[tier]])
        if (proof["setup_sha256"] != setup_sha or proof["precision"] != tier
                or proof["native_weighted_kernel_count"] != rule["operators"] or proof["weighted_fallbacks"]
                or {k["logical_operator"] for k in kernels} != operators
                or any(not allowed(k["native_instruction_variants"]) or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Executed native arithmetic incomplete: " + tier)
        for artifact in proof["artifacts"].values():
            if sha256(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("Proof artifact changed: " + artifact["path"])
        tiers[tier] = {"operators": rule["operators"], "max_rel_l2_vs_restored_operands": reference["max_rel_l2"],
            "max_rel_l2_vs_fp32_output_reference": reference["max_rel_l2_vs_fp32_output_reference"],
            "gemm_output_dtype": reference["gemm_output_dtype"], "stage_check_frames": len(checks),
            "executed_opcodes": sorted({v for k in kernels for v in k["native_instruction_variants"]}),
            "native_instruction_execution_sum": sum(k["native_instruction_execution_sum"] for k in kernels),
            "proof": {"path": str(proof_path), "sha256": sha256(proof_path)}}
    accuracy = load(accuracy_path)
    if (accuracy["setup_sha256"] != setup_sha or accuracy["frames"] != VALIDATION_FRAMES
            or set(accuracy["tiers"]) != set(rule["precisions"])
            or any(t["status"] != "passed" or t["completed_inference_frames"] != VALIDATION_FRAMES
                   for t in accuracy["tiers"].values())
            or sha256(accuracy_path.parent / "results.csv") != accuracy["results_sha256"]):
        raise ValueError("Full-validation accuracy incomplete")
    for tier, row in accuracy["tiers"].items():
        tiers[tier]["full_accuracy"] = {"Car_moderate_3d_AP_R11_percent": row["ap_r11_3d_strict"]["Car"]["moderate"]}
    return {"setup": {"path": str(setup_path), "sha256": setup_sha},
            "accuracy": {"path": str(accuracy_path), "sha256": sha256(accuracy_path)},
            "validation_frames": VALIDATION_FRAMES, "tiers": tiers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=tuple(RULES), required=True)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--proofs", type=Path, required=True)
    parser.add_argument("--accuracy", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True, help="Full regression log")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    text = args.tests.read_text()
    summary = re.search(r"(\d+) passed, (\d+) warnings", text)
    if summary is None or re.search(r"\b(failed|error)", text.splitlines()[-1]):
        raise ValueError("Passing full regression log required")
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "kind": "lowered_kitti_family_review",
        "configurations": {args.configuration: review(args.configuration, args.setup, args.proofs, args.accuracy)},
        "regression_tests": {"passed": int(summary.group(1)), "warnings": int(summary.group(2)),
                             "log": {"path": str(args.tests), "sha256": sha256(args.tests)}},
        "comparison_policy": "Each tier compares only against this family's lowered FP16 (decision D1)",
        "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__))},
        "reviewed_measurement_contract_cells": 0, "phase_b_ready": False, "study_results": False,
        "latency": "not benchmarked"}
    args.output.parent.mkdir(parents=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "configuration": args.configuration}), flush=True)


if __name__ == "__main__":
    main()
