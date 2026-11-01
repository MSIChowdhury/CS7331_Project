"""Cross-check every lowered family on the operand-first glue before re-registration (W6, 2026-10-31).

Per family: the unchanged frozen setup (calibration, per-operator reference) still verifies; the glue record
shows bitwise W2/operand-first agreement for every operator and passed stage checks; every tier has a new
stamped instruction proof with complete native arithmetic; stamped full-validation accuracy is complete.
Accuracy is compared with the W2-glue registration (identical outputs imply identical AP).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from src.data.kitti_manifest import sha256
from src.pipeline.fast_lowering import GLUE
from src.pipeline.fixed_order_dsvt import ENCODER_MEAN

ROOT = Path("experiments/phase_a_setup")
NEW = ROOT / "2026-10-31-fast-lowering"
FAMILIES = {
    "pointpillars_kitti": ("2026-10-30-pp-kitti-lowered-family", "pp-kitti", "kitti",
                           "2026-10-30-pp-kitti-lowered-accuracy"),
    "pointpillars_nuscenes": ("2026-10-30-pp-nuscenes-lowered-family", "pp-nuscenes", "nuscenes",
                              "2026-10-30-pp-nuscenes-lowered-accuracy"),
    "second_kitti": ("2026-10-30-second-lowered-family", "second", "kitti", "2026-10-30-second-lowered-accuracy"),
    "dsvt_kitti": ("2026-10-31-dsvt-lowered-family", "dsvt", "kitti", "2026-10-31-dsvt-lowered-accuracy"),
}
COUNTS = {"pointpillars_kitti": 19, "pointpillars_nuscenes": 19, "second_kitti": 26, "dsvt_kitti": 78}
FRAMES = {"kitti": 3769, "nuscenes": 6019}
OPCODES = {"fp16": "HMMA.16816.F32", "bf16": "HMMA.16816.F32.BF16", "fp8": "QMMA.16832.F32.E4M3.E4M3",
           "fp4": "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X"}


def load(path, expected=None):
    path = Path(path)
    if expected is not None and sha256(path) != expected:
        raise ValueError("Linked evidence changed: " + str(path))
    record = json.loads(path.read_text())
    if record.get("status") != "passed":
        raise ValueError("Unpassed evidence: " + str(path))
    for name, digest in record.get("implementation_sha256", {}).items():
        if sha256(Path(name)) != digest:
            raise ValueError("Evidence source changed: " + name)
    return record


def stamped(record, configuration):
    return record.get("lowering_glue") == GLUE and (
        configuration != "dsvt_kitti" or record.get("dsvt_encoder_mean") == ENCODER_MEAN)


def headline(row, dataset):
    if dataset == "nuscenes":
        return {"mAP": row["map_metric"], "NDS": row["nds"]}
    return {c: row["ap_r11_3d_strict"][c]["moderate"] for c in ("Car", "Pedestrian", "Cyclist")}


def review(configuration):
    setup_dir, name, dataset, old_accuracy = FAMILIES[configuration]
    count = COUNTS[configuration]
    setup_path = ROOT / setup_dir / "setup.json"
    setup, setup_sha = load(setup_path), sha256(setup_path)
    if (setup["kind"] != "lowered_matched_family" or setup["configuration"] != configuration
            or setup["weighted_operators_per_tier"] != count or setup["weighted_fallbacks"]):
        raise ValueError("Complete lowered setup required: " + configuration)
    for path, digest in setup["linked_evidence_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError("Setup linked evidence changed: " + path)
    glue_path = NEW / (name + "-glue") / "glue.json"
    glue = load(glue_path)
    if (glue["setup_sha256"] != setup_sha or glue["lowering_glue"] != GLUE
            or set(glue["tiers"]) != set(setup["precisions"])):
        raise ValueError("Glue equivalence does not cover this setup: " + configuration)
    accuracy_path = NEW / (name + "-accuracy") / "accuracy.json"
    accuracy = load(accuracy_path)
    previous = load(ROOT / old_accuracy / "accuracy.json")
    if (not stamped(accuracy, configuration) or accuracy["setup_sha256"] != setup_sha
            or accuracy["frames"] != FRAMES[dataset] or set(accuracy["tiers"]) != set(setup["precisions"])
            or any(t["status"] != "passed" or t["completed_inference_frames"] != FRAMES[dataset]
                   for t in accuracy["tiers"].values())
            or sha256(accuracy_path.parent / "results.csv") != accuracy["results_sha256"]):
        raise ValueError("Full-validation accuracy incomplete: " + configuration)
    tiers = {}
    for tier in setup["precisions"]:
        reference, checks = setup["reference_checks"][tier], glue["tiers"][tier]["pipeline_checks"]
        operators = {op["name"] for op in reference["operators"]}
        rows = glue["tiers"][tier]["equivalence"]
        if (reference["status"] != "passed" or reference["max_rel_l2"] > reference["threshold_rel_l2"]
                or len(operators) != count or glue["tiers"][tier]["operators"] != count or len(rows) < 2
                or any(r["operators_bitwise_equal"] != count or not r["detections_bitwise_equal"] for r in rows)
                or len(checks) < 2 or any(c["status"] != "passed" or not c["diagnostic_hooks_removed"] for c in checks)):
            raise ValueError("Operator agreement or stage checks incomplete: " + configuration + " " + tier)
        proof_path = NEW / (name + "-instructions") / (dataset + "-" + tier) / "proof.json"
        proof = load(proof_path)
        kernels = proof["kernels"]
        allowed = ((lambda v: bool(v) and all(re.fullmatch(r"IMMA\.\d+\.(S32\.)?S8\.S8(\.SAT)?", o) for o in v))
                   if tier == "int8" else (lambda v: v == [OPCODES[tier]]))
        if (not stamped(proof, configuration) or proof["setup_sha256"] != setup_sha or proof["precision"] != tier
                or proof["native_weighted_kernel_count"] != count or proof["weighted_fallbacks"]
                or {k["logical_operator"] for k in kernels} != operators
                or any(not allowed(k["native_instruction_variants"]) or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Executed native arithmetic incomplete: " + configuration + " " + tier)
        for artifact in proof["artifacts"].values():
            if sha256(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("Proof artifact changed: " + artifact["path"])
        now, before = headline(accuracy["tiers"][tier], dataset), headline(previous["tiers"][tier], dataset)
        tiers[tier] = {"operators": count, "equivalence_frames": len(rows), "stage_check_frames": len(checks),
                       "executed_opcodes": sorted({v for k in kernels for v in k["native_instruction_variants"]}),
                       "native_instruction_execution_sum": sum(k["native_instruction_execution_sum"] for k in kernels),
                       "proof": {"path": str(proof_path), "sha256": sha256(proof_path)},
                       "full_accuracy": now, "identical_to_w2_glue_accuracy": now == before}
    return {"setup": {"path": str(setup_path), "sha256": setup_sha},
            "glue": {"path": str(glue_path), "sha256": sha256(glue_path)},
            "accuracy": {"path": str(accuracy_path), "sha256": sha256(accuracy_path)},
            "validation_frames": FRAMES[dataset], "tiers": tiers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
              "kind": "fast_lowering_family_review", "lowering_glue": GLUE,
              "configurations": {c: review(c) for c in FAMILIES},
              "regression_tests": {"passed": int(summary.group(1)), "warnings": int(summary.group(2)),
                                   "log": {"path": str(args.tests), "sha256": sha256(args.tests)}},
              "comparison_policy": "Each tier compares only against its own family's lowered FP16 (decision D1)",
              "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__))},
              "reviewed_measurement_contract_cells": 0, "phase_b_ready": False, "study_results": False,
              "latency": "not benchmarked"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "families": len(FAMILIES)}), flush=True)


if __name__ == "__main__":
    main()
