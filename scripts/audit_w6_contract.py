"""W6 measurement-contract audit of all 20 active cells from their registered evidence (2026-10-31).

scripts/audit_active_precision_contract.py is pinned by the 2026-10-07 audit and knows only the SECOND spconv
family and TensorRT inspectors. This audit reads every cell's registered evidence (W1 PointPillars families,
SECOND spconv family, lowered families on the operand-first glue, native DSVT explicit-projection path) and
records, per cell: coverage, executed native arithmetic (with the Tensor Core / SIMT split), a complete
per-operator accumulator map tied to the cell's own proof, normalization, fallback policy, accuracy,
production boundary, comparison (matched FP16, decision D1), shape/tactic scope and Docker image.
Nothing is promoted: the shape/tactic accumulator policy and the contract itself stay "pending" until A5.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, approved_scope, validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_backends import FACTORY
from src.pipeline.precision_contract import (CONTRACT_VERSION, TIER_DEFINITIONS, checked_json,
                                             validate_accumulator_contract, weighted_operator_key)
from src.pipeline.study_backends import verify_record

OPERATORS = {"pointpillars_kitti": 19, "pointpillars_nuscenes": 19, "second_kitti": 26, "dsvt_kitti": 78}
NATIVE = {"fp16": r"HMMA\.\d+\.F(32|16)", "bf16": r"HMMA\.\d+\.F32\.BF16", "fp8": r"QMMA\.\d+\.F32\.E4M3\.E4M3",
          "int8": r"(IMMA\.\d+\.(S32\.)?S8\.S8(\.SAT)?|IDP\.4A\.S8\.S8)", "fp4": r"OMMA\.SF\.\d+\.F32\.E2M1\.E2M1\.UE4M3\.4X"}
SECOND_PROOFS = {"fp16": "fp16_instructions", "int8": "instructions"}
NATIVE_DSVT = Path("experiments/phase_a_setup/2026-10-31-native-dsvt")
BOUNDARY = {
    "lowered": "Timed forward includes activation cast/quantization, im2col/sparse gather, padding, FP4 activation "
               "packing, GEMM, output slicing/dequantization and bias; weights are converted/packed once at build "
               "for every tier (operand-first glue, bitwise equal to the W2 glue).",
    "tensorrt": "Timed forward includes TensorRT engine execution and the explicit PyTorch GEMM/normalization "
                "operators of the family; engines are built once offline from frozen calibration.",
    "spconv": "Timed forward includes spconv implicit-GEMM sparse convolutions (padding/conversion inside), TensorRT "
              "2D blocks and GEMM deconvolutions; engines/tactics are built once offline.",
    "native": "Timed forward is the typed PyTorch backbone (explicit Q/K/V/output projections, cuBLAS/cuDNN, "
              "SDPA) with per-operator NVTX ranges; weights are cast once at build.",
}


def kind_of(cell, family):
    if family is None:
        return "native"
    if family.get("factory") == FACTORY:
        return "lowered"
    return "spconv" if family.get("factory") == "SecondMatchedGemmBackend" else "tensorrt"


def proof_of(cell, family, tier):
    if family is None:
        return NATIVE_DSVT / ("instructions/kitti-" + tier) / "proof.json"
    evidence = family["evidence"]
    name = "proof_" + tier if "proof_" + tier in evidence else SECOND_PROOFS[tier]
    return Path(evidence[name]["path"])


def units(variants):
    simt = any(v.startswith("IDP") for v in variants)
    tensor = any(re.match(r"[HIQO]MMA", v) for v in variants)
    return "tensor_core+simt" if simt and tensor else ("simt" if simt else "tensor_core")


def audit_cell(spec, tier, cell):
    record = {"configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
              "precision": tier, "requested_semantics": TIER_DEFINITIONS[tier], "evidence": [], "blockers": [],
              "study_ready": False}
    if cell["status"] != "passed":
        record.update(claim_class="unverified", blockers=["Complete validated implementation missing"])
        return record
    family = verify_record(cell["family"]["path"], cell["family"]["sha256"])[0] if cell.get("family") else None
    kind = kind_of(cell, family)
    proof_path = proof_of(cell, family, tier)
    proof, proof_identity = checked_json(proof_path)
    if proof.get("status") != "passed" or proof.get("precision") != tier or proof.get("dataset") != spec["dataset"]:
        raise ValueError("Instruction proof differs from the cell: " + str(proof_path))
    for name, digest in proof.get("implementation_sha256", {}).items():
        if sha256(Path(name)) != digest:
            raise ValueError("Instruction proof implementation changed: " + name)
    kernels = proof["kernels"]
    count = OPERATORS[spec["id"]]
    names = [weighted_operator_key(k) for k in kernels]
    arithmetic = all(k["native_instruction_variants"] and k["native_instruction_execution_sum"] > 0
                     and k["executed_native_instruction_sites"]
                     and all(re.fullmatch(NATIVE[tier], v) for v in k["native_instruction_variants"]) for k in kernels)
    accumulators = [{"logical_operator": weighted_operator_key(k),
                     "matrix_accumulator_precisions": k.get("matrix_accumulator_precisions", [k["accumulator_precision"]]),
                     "evidence": proof_identity, "frame": proof["frame"]} for k in kernels]
    observed = sorted({a for e in accumulators for a in e["matrix_accumulator_precisions"]})
    split = {}
    for k in kernels:
        split[units(k["native_instruction_variants"])] = split.get(units(k["native_instruction_variants"]), 0) + 1
    if family is not None:
        normalization = family.get("normalization")
        fallbacks = family.get("weighted_fallbacks", [])
        accuracy = family["evidence"]["accuracy"]
        matched = cell.get("matched_fp16", {}).get("family", cell["family"])
        record["evidence"] += [cell["family"], *family["evidence"].values()]
    else:
        setup, setup_identity = checked_json(NATIVE_DSVT / "setup" / "setup.json")
        normalization, fallbacks = setup["normalization"], setup["weighted_fallbacks"]
        accuracy = {"path": cell["source"], "sha256": cell["source_sha256"]}
        matched = {"configuration_cell": "dsvt_kitti/fp16", "evidence": cell.get("matched_fp16_source", accuracy)}
        record["evidence"] += [setup_identity, accuracy]
    record["evidence"].append(proof_identity)
    accuracy_record = verify_record(accuracy["path"], accuracy["sha256"])[0]
    record.update(
        claim_class="native_backbone_all_weighted" if arithmetic and not fallbacks and len(kernels) == count
                    else "incomplete_native_evidence",
        backend=cell.get("backend"), backend_kind=kind, evidence_level="executed_weighted_instructions",
        weighted_operator_count=len(kernels), requested_operand_operator_count=len(kernels) if arithmetic else None,
        fallback_operator_count=len(fallbacks), arithmetic_units=split,
        accumulator_precision=observed[0] if len(observed) == 1 else "per_operator",
        operator_accumulators=accumulators,
        accumulator_policy={"selection": "fixed" if kind == "lowered" else "backend_tactic",
                            "evidence_scope": "captured_training_frames", "captured_frames": [proof["frame"]],
                            "shape_generalization": "not established", "review": "pending",
                            "description": ("API-fixed compute types (cuBLAS FP32 / INT32, CUTLASS FP32)" if kind == "lowered"
                                            else "Accumulator chosen by the backend tactic at the captured shape")},
        native_instruction_proof=proof_identity, executed_opcodes=sorted({v for k in kernels for v in k["native_instruction_variants"]}),
        normalization_policy=normalization, weighted_fallbacks=fallbacks,
        accuracy_evidence={**accuracy, "frames": accuracy_record.get("frames")},
        comparison_policy={"matched_fp16": matched, "rule": "Compare only against the matched FP16 of the same backend family (D1)"},
        production_boundary=BOUNDARY[kind],
        shape_tactic_policy="Instruction/accumulator evidence covers one frozen training frame after ten warmups; "
                            "other shapes may select other tactics. Not extrapolated.",
        docker_image="bmq:sparse-int8" if kind == "spconv" else "bmq:latest",
        lowering_glue=(family or {}).get("lowering_glue"),
        acceptance={"coverage": "passed" if len(kernels) == count and len(set(names)) == count else "failed",
                    "native_arithmetic": "passed" if arithmetic else "failed",
                    "accumulator": "evidence_verified_policy_pending",
                    "accuracy": "passed" if accuracy_record.get("status") == "passed" else "failed",
                    "normalization": "passed" if normalization else "failed",
                    "fallback_policy": "passed" if not fallbacks else "failed",
                    "production_boundary": "passed"})
    validate_accumulator_contract(record)
    record["blockers"] = ["Accumulator shape/tactic policy review pending (A5)",
                          "Measurement-contract review and A5 acceptance pending (Sameer)"]
    record["blockers"] += [k + " " + v for k, v in record["acceptance"].items() if v == "failed"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory, identity = checked_json(args.inventory)
    validate_active_inventory(inventory)
    _, scope = approved_scope()
    entries = {e["id"]: e for e in inventory["configs"]}
    cells = [audit_cell(spec, tier, entries[spec["id"]]["precision"][tier])
             for spec in CONFIGURATIONS for tier in ACTIVE_PRECISIONS]
    complete = [c for c in cells if c.get("acceptance") and all(
        v == "passed" for k, v in c["acceptance"].items() if k != "accumulator")]
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "w6_measurement_contract_audit",
              "contract_version": CONTRACT_VERSION, "inventory": identity, "scope": scope,
              "contract_review": "pending", "phase_b_ready": False, "study_results": False,
              "observations": "not evaluated", "cells": cells,
              "execution_validated_cells": sum(c["claim_class"] != "unverified" for c in cells),
              "evidence_complete_cells": len(complete), "study_ready_cells": 0,
              "implementation_sha256": {str(p): sha256(p) for p in (
                  Path("scripts/audit_w6_contract.py"), Path("src/pipeline/precision_contract.py"),
                  Path("src/pipeline/active_scope.py"), Path("src/pipeline/active_precision_contract.py"),
                  Path("PRECISION_CONTRACT.md"))},
              "interpretation": "Evidence-complete means every acceptance item except the reviewed shape/tactic "
                                "accumulator policy passed. Phase B stays refused until A5."}
    args.output.mkdir(parents=True)
    (args.output / "contract.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["configuration", "precision", "backend_kind", "backend", "weighted_operator_count",
              "fallback_operator_count", "accumulator_precision", "arithmetic_units", "executed_opcodes", "docker_image"]
    with (args.output / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for c in cells:
            writer.writerow({k: json.dumps(c.get(k)) if isinstance(c.get(k), (dict, list)) else c.get(k) for k in fields})
    print(json.dumps({"cells": len(cells), "evidence_complete": len(complete), "study_ready": 0,
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
