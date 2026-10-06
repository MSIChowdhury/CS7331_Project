"""Reject provenance laundering and incomplete native-precision contracts."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS
from src.pipeline.precision_contract import (
    CONTRACT_VERSION, TIER_DEFINITIONS, inspect_weighted_layers, require_precision_contract,
)
from scripts.audit_backbone_operators import training_ids


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete_contract(tmp_path):
    inventory = tmp_path / "inventory.json"
    inventory.write_text("{}")
    evidence = tmp_path / "evidence.json"
    evidence.write_text('{"synthetic_test_fixture": true}')
    implementation = tmp_path / "implementation.py"
    implementation.write_text("# Synthetic unit test provenance only")
    cells = []
    for spec in CONFIGURATIONS:
        for tier in PRECISIONS:
            accumulator = "INT32" if tier.startswith("int") else "FP32"
            proof = tmp_path / (spec["id"] + "_" + tier + "_instructions.json")
            proof.write_text(json.dumps({
                "synthetic_test_fixture": True, "status": "passed", "pipeline": spec["pipeline"],
                "dataset": spec["dataset"], "precision": tier, "frame": "synthetic-training-frame",
                "kernels": [{"logical_operator": "synthetic-weighted-op",
                             "matrix_accumulator_precisions": [accumulator],
                             "executed_native_instruction_sites": 1, "native_instruction_execution_sum": 1}]
            }))
            cells.append({
                "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
                "precision": tier, "study_ready": True,
                "blockers": [], "claim_class": "native_backbone_all_weighted",
                "requested_semantics": TIER_DEFINITIONS[tier],
                "accumulator_precision": accumulator, "weighted_operator_count": 1,
                "operator_accumulators": [{
                    "logical_operator": "synthetic-weighted-op", "matrix_accumulator_precisions": [accumulator],
                    "frame": "synthetic-training-frame", "evidence": {"path": str(proof), "sha256": digest(proof)}
                }],
                "accumulator_policy": {
                    "selection": "fixed", "evidence_scope": "captured_training_frames",
                    "captured_frames": ["synthetic-training-frame"],
                    "shape_generalization": "not established", "review": "passed"
                },
                "acceptance": {key: "passed" for key in (
                    "coverage", "native_arithmetic", "accumulator", "accuracy",
                    "normalization", "fallback_policy", "production_boundary")},
                "evidence": [{"path": str(evidence), "sha256": digest(evidence)}],
            })
    report = {"contract_version": CONTRACT_VERSION, "phase_b_ready": True,
              "contract_review": "passed", "inventory": {"sha256": digest(inventory)},
              "cells": cells, "implementation_sha256": {str(implementation): digest(implementation)}}
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(report))
    return path, inventory, report, evidence


def save_report(path, report):
    path.write_text(json.dumps(report))


def test_full_contract_is_required_not_just_ready_flag(tmp_path):
    path, inventory, report, _ = complete_contract(tmp_path)
    require_precision_contract(path, inventory)
    report["cells"].pop()
    save_report(path, report)
    with pytest.raises(ValueError, match="24-cell"):
        require_precision_contract(path, inventory)


def test_duplicate_cell_cannot_replace_missing_tier(tmp_path):
    path, inventory, report, _ = complete_contract(tmp_path)
    report["cells"][-1] = copy.deepcopy(report["cells"][0])
    save_report(path, report)
    with pytest.raises(ValueError, match="24-cell"):
        require_precision_contract(path, inventory)


@pytest.mark.parametrize("claim", ["typed_cuda_execution", "weight_only", "fake_quant",
                                   "requested_formats_on_all_inspected_weighted_operators"])
def test_insufficient_claim_cannot_be_promoted_by_ready_flag(tmp_path, claim):
    path, inventory, report, _ = complete_contract(tmp_path)
    report["cells"][0]["claim_class"] = claim
    save_report(path, report)
    with pytest.raises(ValueError, match="reviewed native"):
        require_precision_contract(path, inventory)


def test_unknown_accumulator_and_missing_accuracy_block_measurement(tmp_path):
    path, inventory, report, _ = complete_contract(tmp_path)
    report["cells"][0]["accumulator_precision"] = "not independently verified"
    save_report(path, report)
    with pytest.raises(ValueError, match="Accumulator"):
        require_precision_contract(path, inventory)
    report["cells"][0]["accumulator_precision"] = "FP32"
    report["cells"][0]["acceptance"]["accuracy"] = "pending"
    save_report(path, report)
    with pytest.raises(ValueError, match="acceptance"):
        require_precision_contract(path, inventory)


def test_changed_evidence_and_inventory_block_measurement(tmp_path):
    path, inventory, report, evidence = complete_contract(tmp_path)
    evidence.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="evidence changed"):
        require_precision_contract(path, inventory)
    inventory.write_text('{"other": true}')
    with pytest.raises(ValueError, match="incomplete or unreviewed"):
        require_precision_contract(path, inventory)


def test_inspector_keeps_accumulator_unknown_and_conversion_out_of_coverage():
    rows = inspect_weighted_layers({"Layers": [
        {"Name": "cast", "LayerType": "kgen", "Inputs": [{"Format/Datatype": "FP4"}]},
        {"Name": "conv", "LayerType": "CaskConvolution",
         "Inputs": [{"Format/Datatype": "Half"}], "Outputs": [{"Format/Datatype": "Half"}]},
    ]}, "fp4")
    assert len(rows) == 1
    assert not rows[0]["requested_operand_format_observed"]
    assert rows[0]["accumulator_precision"] == "not independently verified"


def test_training_shape_audit_rejects_heldout_or_duplicated_frames():
    roles = {"calibration": ["a", "b", "c"], "controller_train": ["a", "b", "c"],
             "full_validation": ["heldout"]}
    assert training_ids({"roles": roles}) == ["a", "b", "c"]
    roles["full_validation"].append("b")
    with pytest.raises(ValueError, match="disjoint"):
        training_ids({"roles": roles})
