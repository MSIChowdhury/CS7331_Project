"""Reject false uniformity, incomplete maps and stale or unexecuted accumulator proof."""
import copy
import json
from pathlib import Path
import pytest
from src.data.kitti_manifest import sha256
from src.pipeline.precision_contract import validate_accumulator_contract


def fixture(tmp_path):
    path = tmp_path / "instruction-proof.json"
    proof = {
        "status": "passed", "pipeline": "second", "dataset": "kitti", "precision": "fp16",
        "frame": "synthetic-training-frame",
        "kernels": [
            {"logical_operator": "backbone_3d.a", "matrix_accumulator_precisions": ["FP16"],
             "executed_native_instruction_sites": 4, "native_instruction_execution_sum": 200},
            {"logical_operator": "backbone_3d.b", "matrix_accumulator_precisions": ["FP32"],
             "executed_native_instruction_sites": 8, "native_instruction_execution_sum": 400},
        ],
    }
    path.write_text(json.dumps(proof))
    cell = {
        "pipeline": "second", "dataset": "kitti", "precision": "fp16",
        "accumulator_precision": "per_operator", "weighted_operator_count": 2,
        "accumulator_policy": {
            "selection": "backend_tactic", "evidence_scope": "captured_training_frames",
            "captured_frames": [proof["frame"]], "shape_generalization": "not established", "review": "pending"},
        "operator_accumulators": [
            {"logical_operator": kernel["logical_operator"],
             "matrix_accumulator_precisions": kernel["matrix_accumulator_precisions"],
             "frame": proof["frame"], "evidence": {"path": str(path), "sha256": sha256(path)}}
            for kernel in proof["kernels"]],
    }
    return cell, proof, path


def resave(cell, proof, path):
    path.write_text(json.dumps(proof))
    for row in cell["operator_accumulators"]:
        row["evidence"]["sha256"] = sha256(path)


def test_mixed_accumulation_is_representable_but_review_is_required(tmp_path):
    cell, _, _ = fixture(tmp_path)
    validate_accumulator_contract(cell)
    with pytest.raises(ValueError, match="unreviewed"):
        validate_accumulator_contract(cell, require_review=True)
    cell["accumulator_policy"]["review"] = "passed"
    validate_accumulator_contract(cell, require_review=True)


@pytest.mark.parametrize("uniform", ["FP16", "FP32"])
def test_boundary_or_majority_dtype_cannot_replace_actual_mixed_accumulation(tmp_path, uniform):
    cell, _, _ = fixture(tmp_path)
    cell["accumulator_precision"] = uniform
    with pytest.raises(ValueError, match="Uniform"):
        validate_accumulator_contract(cell)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unknown", "frame", "scope"])
def test_incomplete_or_unbounded_operator_map_is_rejected(tmp_path, corruption):
    cell, _, _ = fixture(tmp_path)
    if corruption == "missing":
        cell["operator_accumulators"].pop()
    elif corruption == "duplicate":
        cell["operator_accumulators"][1] = copy.deepcopy(cell["operator_accumulators"][0])
    elif corruption == "unknown":
        cell["operator_accumulators"][0]["matrix_accumulator_precisions"] = ["unknown"]
    elif corruption == "frame":
        cell["operator_accumulators"][0]["frame"] = "another-frame"
    elif corruption == "scope":
        cell["accumulator_policy"]["shape_generalization"] = "every runtime shape"
    with pytest.raises(ValueError):
        validate_accumulator_contract(cell)


@pytest.mark.parametrize("corruption", ["static", "wrong_type", "wrong_tier", "wrong_dataset", "duplicate_proof"])
def test_resigned_metadata_still_requires_matching_executed_proof(tmp_path, corruption):
    cell, proof, path = fixture(tmp_path)
    if corruption == "static":
        proof["kernels"][0]["native_instruction_execution_sum"] = 0
    elif corruption == "wrong_type":
        proof["kernels"][0]["matrix_accumulator_precisions"] = ["FP32"]
    elif corruption == "wrong_tier":
        proof["precision"] = "int8"
    elif corruption == "wrong_dataset":
        proof["dataset"] = "nuscenes"
    elif corruption == "duplicate_proof":
        proof["kernels"].append(copy.deepcopy(proof["kernels"][0]))
    resave(cell, proof, path)
    with pytest.raises(ValueError):
        validate_accumulator_contract(cell)


def test_changed_proof_cannot_be_hidden_by_accumulator_label(tmp_path):
    cell, proof, path = fixture(tmp_path)
    proof["kernels"][0]["native_instruction_execution_sum"] = 0
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="evidence changed"):
        validate_accumulator_contract(cell)

def test_scalar_label_cannot_hide_a_removed_operator_map(tmp_path):
    cell, _, _ = fixture(tmp_path)
    cell["accumulator_precision"] = "FP32"
    del cell["operator_accumulators"]
    with pytest.raises(ValueError, match="complete weighted"):
        validate_accumulator_contract(cell)
