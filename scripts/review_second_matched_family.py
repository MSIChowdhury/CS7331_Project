"""Prepare a paired SECOND backend contract, retaining the full-study review gate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.precision_contract import checked_json
from src.pipeline.configurations import CONFIGURATIONS


def verified(path, expected=None):
    record, identity = checked_json(path, expected)
    if record.get("status") != "passed":
        raise ValueError("Incomplete evidence: " + str(path))
    for filename, digest in record.get("implementation_sha256", {}).items():
        if sha256(Path(filename)) != digest:
            raise ValueError("Implementation changed: " + filename)
    for artifact in record.get("artifacts", {}).values():
        if sha256(Path(artifact["path"])) != artifact["sha256"]:
            raise ValueError("Evidence artifact changed: " + artifact["path"])
    return record, identity


def logical_operator(kernel):
    if kernel["component"] == "sparse":
        return "backbone_3d." + kernel["logical_range"]
    if kernel["component"] == "deconv_gemm":
        return "backbone_2d." + kernel["logical_range"]
    if kernel["component"] == "dense_conv" and kernel.get("engine_layer"):
        return "backbone_2d." + kernel["logical_range"] + "/" + kernel["engine_layer"]
    raise ValueError("Unidentified logical weighted operator")


def paired_instruction_rows(fp16, int8):
    rows = {}
    for tier, proof in (("fp16", fp16), ("int8", int8)):
        if (proof["native_weighted_kernel_count"] != 26
                or proof["coverage"] != {"sparse": 12, "dense_conv": 12, "deconv_gemm": 2}):
            raise ValueError("Complete weighted instruction coverage required")
        mapped = {}
        for kernel in proof["kernels"]:
            key = logical_operator(kernel)
            if key in mapped:
                raise ValueError("Duplicate logical weighted operator")
            if not kernel["executed_native_instruction_sites"] or kernel["native_instruction_execution_sum"] <= 0:
                raise ValueError("Executed native arithmetic required")
            accumulators = kernel.get("matrix_accumulator_precisions", [kernel["accumulator_precision"]])
            if not accumulators or not set(accumulators) <= ({"FP16", "FP32"} if tier == "fp16" else {"INT32"}):
                raise ValueError("Unknown or incompatible matrix accumulator")
            mapped[key] = {
                "logical_operator": key, "component": kernel["component"],
                "weighted_weights": "FP16" if tier == "fp16" else "signed INT8",
                "weighted_activations": "FP16" if tier == "fp16" else "signed INT8",
                "matrix_accumulator_precisions": accumulators,
                "kernel_name": kernel["kernel_name"],
                "native_instruction_variants": kernel["native_instruction_variants"],
                "executed_native_instruction_sites": kernel["executed_native_instruction_sites"],
                "instruction_execution_sum": kernel["native_instruction_execution_sum"]
            }
        if len(mapped) != 26 or dict(Counter(row["component"] for row in mapped.values())) != proof["coverage"]:
            raise ValueError("Logical operator coverage incomplete")
        rows[tier] = mapped
    if set(rows["fp16"]) != set(rows["int8"]):
        raise ValueError("The compared weighted topology differs")
    if fp16["frame"] != int8["frame"] or fp16["setup_sha256"] != int8["setup_sha256"]:
        raise ValueError("Both captures must use the same frozen frame/backend setup")
    return {tier: [mapped[key] for key in sorted(mapped)] for tier, mapped in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = Path("experiments/phase_a_setup")
    paths = {
        "int8_recheck": base / "2026-10-05-second-matched-runtime-audit/int8_recheck.json",
        "fp16_instructions": base / "2026-10-05-second-matched-fp16-instructions/proof.json",
        "runtime": base / "2026-10-05-second-matched-runtime-audit/audit.json"
    }
    records, evidence = {}, {}
    for name, path in paths.items():
        records[name], evidence[name] = verified(path)
    for name, identity in records["int8_recheck"]["evidence"].items():
        records[name], evidence[name] = verified(identity["path"], identity["sha256"])
    setup, accuracy, int8, fp16, runtime = (records[name] for name in
        ("setup", "accuracy", "instructions", "fp16_instructions", "runtime"))
    expected_setup = evidence["setup"]["sha256"]
    if any(record["setup_sha256"] != expected_setup for record in (accuracy, int8, fp16, runtime)):
        raise ValueError("Paired setup provenance mismatch")
    if not fp16["capture_hooks_removed"] or runtime["training_frame_ids"] != setup["calibration_ids"][:3]:
        raise ValueError("Training frame/cleanup policy changed")
    spec = next(item for item in CONFIGURATIONS if item["id"] == "second_kitti")
    if setup["checkpoint_sha256"] != spec["checkpoint_sha256"] or accuracy["frames"] != 3769:
        raise ValueError("Pinned checkpoint/full-validation protocol changed")
    operators = paired_instruction_rows(fp16, int8)
    for tier in ("fp16", "int8"):
        actual = runtime["tiers"][tier]
        if (not actual["diagnostic_hooks_removed"] or not actual["sparse_normalization_checkpoint_exact"]
                or actual["weighted_fallbacks"] or len(actual["sparse_geometry"]) != 12
                or len(actual["frames"]) != 3 or accuracy["tiers"][tier]["completed_inference_frames"] != 3769
                or actual["normalization"] != accuracy["tiers"][tier]["normalization"]):
            raise ValueError("Incomplete paired production/native accuracy evidence")
        for frame in actual["frames"].values():
            if (not frame["finite_predictions"] or len(frame["sparse"]) != 12 or len(frame["deconv"]) != 2):
                raise ValueError("Incomplete runtime geometry coverage")
        for row in operators[tier]:
            if row["component"] == "sparse":
                name = row["logical_operator"].removeprefix("backbone_3d.")
                row["runtime_geometry"] = actual["sparse_geometry"][name]
                row["captured_frame_shape"] = actual["frames"][fp16["frame"]]["sparse"][name]
                if tier == "int8":
                    ranges = setup["sparse_ranges"][name]
                    row["scaling"] = {
                        "input_scale": max(ranges["input_absmax"]/127, 1e-8),
                        "output_scale": max(ranges["output_absmax"]/127, 1e-8),
                        "zero_point": 0, "weight": "symmetric per-output-channel absmax/127",
                        "activation": "frozen per-layer training absmax/127", "rounding": "torch quantization",
                        "calibration": "100 frozen training identities; output ranges from original FP32 sparse model"
                    }
            elif row["component"] == "deconv_gemm":
                name = row["logical_operator"].removeprefix("backbone_2d.")
                row["captured_frame_shape"] = actual["frames"][fp16["frame"]]["deconv"][name]
                if tier == "int8":
                    index = int(name.split(".")[1])
                    row["scaling"] = {
                        "input_scale": setup["deconv_input_scales"][index], "zero_point": 0,
                        "weights": "symmetric per-matrix-column absmax/127",
                        "activation": "frozen 100 deployed-INT8-block training output absmax/127",
                        "rounding": "torch round ties-to-even; clamp [-127,127]"
                    }
            else:
                # Engine inspection is linked as metadata; executed arithmetic
                # comes from the separate per-layer PC-correlated proof.
                block_index = int(row["logical_operator"].split("blocks.")[1].split("/")[0])
                layer_name = row["logical_operator"].split("/", 1)[1]
                tier_meta = setup["blocks"][block_index]["engines"][tier]
                details, identity = checked_json(tier_meta["inspector_path"], tier_meta["inspector_sha256"])
                layers = [layer for layer in details["Layers"] if layer["Name"] == layer_name]
                if len(layers) != 1:
                    raise ValueError("Weighted dense engine metadata missing")
                row["engine_layer_metadata"] = layers[0]
                row["engine_inspector"] = identity
                if tier == "int8":
                    row["scaling"] = {
                        "recipe": "Pinned TensorRT implicit signed W8A8 entropy calibration; symmetric internal engine scales",
                        "calibration": "100 frozen deployed sparse outputs; block 1 fed by deployed INT8 block 0",
                        "exact_internal_scales": "Serialized frozen engine; not exposed as independent inspector scale values"
                    }
            if tier == "fp16":
                row["scaling"] = "none"
    test_path = base / "2026-10-05-second-matched-fp16-instructions/tests.txt"
    if "120 passed" not in test_path.read_text() or " failed" in test_path.read_text():
        raise ValueError("Current full regression evidence required")
    results = Path(records["int8_recheck"]["results"]["path"])
    if sha256(results) != records["int8_recheck"]["results"]["sha256"]:
        raise ValueError("Native accuracy ResultRows changed")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "configuration": "second_kitti", "pipeline": "second", "dataset": "kitti",
        "kind": "prepared_matched_backend_contract", "factory": "SecondMatchedGemmBackend",
        "phase_b_ready": False, "measurement_contract_review": "pending",
        "registered_study_factory": False, "study_results": False, "latency": "not benchmarked",
        "energy": "not measured", "evidence": evidence, "operators": operators,
        "weighted_operators_per_tier": 26, "weighted_fallbacks": [],
        "fp16_matrix_accumulator_operator_counts": fp16["matrix_accumulator_operator_counts"],
        "int8_matrix_accumulator_operator_counts": {"INT32": 26},
        "accumulator_scope": "Executed matrix instructions on frozen 000095; not a promise of every runtime tactic or epilogue precision",
        "comparison_policy": runtime["comparison_policy"],
        "normalization": runtime["tiers"]["fp16"]["normalization"],
        "cost_policy": "Precision-dependent sparse channel padding/tactics and all deployment transforms included; fixed weight preparation excluded",
        "accuracy": records["int8_recheck"]["Car_moderate_strict_3d_AP_R11_percent"],
        "strict_3d_AP_R40_int8_minus_fp16_pp": records["int8_recheck"]["strict_3d_AP_R40_int8_minus_fp16_pp"],
        "accuracy_results": {"path": str(results), "sha256": sha256(results)},
        "tests": {"path": str(test_path), "sha256": sha256(test_path), "passed": 120},
        "registered_execution_cells": 11, "additional_complete_execution_candidates": 1,
        "reviewed_measurement_contract_cells": 0, "remaining_complete_paths": 12,
        "remaining": [
            "Integrate this frozen matched family into the registered study factory/inventory",
            "Extend the measurement contract schema to carry per-operator heterogeneous/tactic-dependent accumulation",
            "Finish the other 12 complete native precision implementations with matched evidence",
            "Review all 24 measurement contracts and A5 before the full Phase B sweep"
        ],
        "limitations": [
            "Per-operator accumulation varies within the FP16 backbone; the current global schema only accepts a single accumulator value",
            "Sparse default fp32_accum=None leaves tactic-dependent accumulation; one-frame proof is explicitly bounded",
            "The INT8 accuracy losses remain; no held-out selection, new training, QAT or accuracy claim",
            "Internal TRT quantization scales reside in the pinned engine; do not invent unavailable values",
            "No E1-E4 observations, publication figures or Phase C work"
        ],
        "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__)), "tests/test_second_fp16_instructions.py": sha256(Path("tests/test_second_fp16_instructions.py"))}
    }
    args.output.mkdir(parents=True)
    (args.output / "review.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": "passed", "weighted_per_tier": 26,
                      "fp16_accumulators": summary["fp16_matrix_accumulator_operator_counts"],
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
