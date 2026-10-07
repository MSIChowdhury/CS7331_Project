"""Audit all 20 active precision cells without benchmarking or changing support claims."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS, approved_scope, validate_active_inventory
from src.pipeline.precision_contract import (
    CONTRACT_VERSION, TIER_DEFINITIONS, checked_json, inspect_weighted_layers,
    validate_accumulator_contract, weighted_operator_key,
)

BASE = Path("experiments/phase_a_setup")


def audit_cell(spec, tier, entry):
    support = entry["precision"][tier]
    cell = {"configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
            "precision": tier, "requested_semantics": TIER_DEFINITIONS[tier],
            "legacy_support_status": support["status"], "execution_validated": False,
            "claim_class": "unverified", "evidence": [], "weighted_operator_count": None,
            "requested_operand_operator_count": None, "fallback_operator_count": None,
            "accumulator_precision": "not independently verified",
            "native_instruction_proof": "not yet associated with a complete study implementation",
            "normalization_policy": "record per implementation; do not infer from tier",
            "calibration_recipe": None, "study_ready": False, "blockers": []}
    if support.get("source"):
        record, source = checked_json(support["source"], support.get("source_sha256"))
        cell["evidence"].append(source)
        if record.get("pipeline") != spec["pipeline"] or record.get("dataset") != spec["dataset"]:
            raise ValueError("Precision source configuration mismatch")
    else:
        record = {}
    if support["status"] != "passed":
        cell["blockers"].append("Complete validated implementation missing")
        if record.get("error"):
            cell["execution_error"] = record["error"]
        return cell
    if record.get("checkpoint_sha256") != spec["checkpoint_sha256"]:
        raise ValueError("Precision source checkpoint mismatch")
    cell["execution_validated"] = True
    cell["backend"] = support.get("backend", record.get("backend", "pytorch/spconv or pytorch"))
    cell["calibration_recipe"] = {
        k: v for k, v in (record.get("calibration") or {}).items() if k != "ids"}
    if support.get("family"):
        from src.pipeline.study_backends import verified_second_family
        family, records = verified_second_family(
            support["family"]["path"], support["family"]["sha256"], spec, support["data_manifest"], tier)
        name = "fp16_instructions" if tier == "fp16" else "instructions"
        proof = records[name]
        proof_identity = family["evidence"][name]
        cell.update(
            claim_class="native_backbone_all_weighted", evidence_level="executed_weighted_instructions",
            weighted_operator_count=26, requested_operand_operator_count=26, fallback_operator_count=0,
            accumulator_precision="per_operator",
            operator_accumulators=[{
                "logical_operator": weighted_operator_key(kernel),
                "matrix_accumulator_precisions": kernel.get(
                    "matrix_accumulator_precisions", [kernel["accumulator_precision"]]),
                "evidence": proof_identity, "frame": proof["frame"]
            } for kernel in proof["kernels"]],
            accumulator_policy={
                "selection": "backend_tactic", "evidence_scope": "captured_training_frames",
                "captured_frames": [proof["frame"]], "shape_generalization": "not established", "review": "pending",
                "description": "Executed matrix types at captured shape; sparse fp32_accum=None and native tactic choice remain explicit"
            },
            native_instruction_proof=proof_identity,
            normalization_policy=family["normalization"], comparison_policy=family["comparison_policy"],
            production_boundary=records["runtime"]["tiers"][tier]["deployment_costs_inside_forward"],
            accuracy_evidence=family["evidence"]["accuracy"],
            weighted_layers=records["paired_review"]["operators"][tier],
            acceptance={
                "coverage": "passed", "native_arithmetic": "passed",
                "accumulator": "evidence_verified_policy_pending", "accuracy": "passed",
                "normalization": "passed", "fallback_policy": "passed",
                "production_boundary": "passed"
            })
        cell["evidence"].extend(family["evidence"].values())
        validate_accumulator_contract(cell)
        cell["blockers"].extend([
            "Captured-shape/tactic-dependent accumulator policy requires formal measurement review",
            "Complete 20-cell precision grid and A5 acceptance remain required before measurement"
        ])
        return cell
    if support.get("inspector"):
        artifact = support["inspector"]
        details, source = checked_json(artifact["path"], artifact["expected_sha256"])
        cell["evidence"].append(source)
        engine = support["engine"]
        if sha256(Path(engine["path"])) != engine["expected_sha256"]:
            raise ValueError("Precision engine changed")
        cell["engine"] = {"path": engine["path"], "sha256": engine["expected_sha256"]}
        layers = inspect_weighted_layers(details, tier)
        expected = record["coverage"]
        native = sum(layer["requested_operand_format_observed"] for layer in layers)
        if (len(layers) != expected["convolution_layers"]
                or native != expected["native_convolution_layers"]):
            raise ValueError("Weighted coverage disagrees with frozen precision evidence")
        cell.update(weighted_operator_count=len(layers), requested_operand_operator_count=native,
                    fallback_operator_count=len(layers) - native, weighted_layers=layers,
                    claim_class="mixed_precision_backbone" if native < len(layers)
                                else "requested_formats_on_all_inspected_weighted_operators",
                    evidence_level="engine_inspector_operand_formats",
                    normalization_policy="TensorRT may fuse normalization; graph/engine policy must be recorded")
        if native < len(layers):
            cell["blockers"].append("Higher-precision weighted fallbacks need frozen comparison policy")
    else:
        weighted = record.get("weighted_execution", {})
        cell["typed_module_observations"] = weighted
        cell["backbone_execution"] = record.get("backbone_execution", {})
        cell["claim_class"] = "typed_cuda_execution"
        cell["evidence_level"] = "module_inputs/parameters" if weighted else "stage_boundary_dtypes"
        cell["blockers"].append("Complete weighted/functional operator coverage must be associated with this implementation")
    cell["blockers"].extend([
        "Accumulator and executed weighted instruction evidence must be associated with implementation",
        "Normalization and functional-operation precision must be frozen",
        "Production timing path and matching accuracy provenance require reviewed association",
    ])
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=BASE / "2026-10-07-five-native-scope/inventory.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory, identity = checked_json(args.inventory)
    validate_active_inventory(inventory)
    _, scope = approved_scope()
    entries = {row["id"]: row for row in inventory["configs"]}
    cells = [audit_cell(spec, tier, entries[spec["id"]])
             for spec in CONFIGURATIONS for tier in PRECISIONS]
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "precision_semantics_audit", "contract_version": CONTRACT_VERSION,
              "inventory": identity, "contract_review": "pending",
              "phase_b_ready": False, "study_results": False, "observations": "not evaluated",
              "implementation_sha256": {str(path): sha256(path) for path in
                  (Path(__file__).relative_to(Path.cwd()), Path("src/pipeline/precision_contract.py"), Path("src/pipeline/active_scope.py"), Path("src/pipeline/active_precision_contract.py"), Path("PRECISION_CONTRACT.md"), Path("METHODOLOGY.md"))},
              "scope_change_authorized": True, "scope": scope, "cells": cells,
              "execution_validated_cells": sum(c["execution_validated"] for c in cells),
              "study_ready_cells": sum(c["study_ready"] for c in cells),
              "interpretation": "Legacy execution support is not a complete measurement contract. "
                                "Unknown precision is retained explicitly, never inferred as FP32 or zero."}
    args.output.mkdir(parents=True)
    (args.output / "contract.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["configuration", "pipeline", "dataset", "precision", "legacy_support_status",
              "execution_validated", "claim_class", "weighted_operator_count",
              "requested_operand_operator_count", "fallback_operator_count", "study_ready", "blockers"]
    with (args.output / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cell in cells:
            row = {k: cell[k] for k in fields}
            row["blockers"] = "; ".join(cell["blockers"])
            writer.writerow(row)
    lines = [
        "# Phase B precision contract audit", "",
        "All 20 active cells are retained. This is a provenance/semantics audit, not an E1–E4 result.", "",
        "| Configuration | Tier | Execution evidence | Requested-format operators | Fallback operators |",
        "|---|---|---|---:|---:|",
    ]
    for c in cells:
        count = (f"{c['requested_operand_operator_count']}/{c['weighted_operator_count']}"
                 if c["weighted_operator_count"] is not None else "unknown")
        fallback = str(c["fallback_operator_count"]) if c["fallback_operator_count"] is not None else "unknown"
        lines.append(f"| {c['configuration']} | {c['precision']} | {c['claim_class']} | {count} | {fallback} |")
    lines.extend(["", f"Execution-validated cells: {report['execution_validated_cells']}/20. "
                  "Reviewed measurement-contract cells: 0/20.",
                  "", "Execution registration is separate from formal measurement readiness; mixed/tactic-dependent accumulation is retained.",
                  "Operand formats do not establish weight storage, accumulator precision or executed instruction coverage.",
                  "Three KITTI and two nuScenes transposed convolutions use FP16 in each non-FP16 PointPillars path.",
                  "No unsupported/fake-quant/weight-only path is relabeled native.",
                  "", "See PRECISION_CONTRACT.md for the comparison and acceptance rules.", ""])
    (args.output / "README.md").write_text("\n".join(lines))
    print(json.dumps({"cells": len(cells), "execution_validated": report["execution_validated_cells"],
                      "study_ready": report["study_ready_cells"], "phase_b_ready": False}, indent=2))


if __name__ == "__main__":
    main()
