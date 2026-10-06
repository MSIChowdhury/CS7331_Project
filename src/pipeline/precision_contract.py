"""Precision semantics and fail-closed provenance checks for Phase B."""
import json
from pathlib import Path

from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS

CONTRACT_VERSION = 2
TIER_DEFINITIONS = {
    "fp16": {"weights": "IEEE FP16", "activations": "IEEE FP16", "scaling": "none"},
    "bf16": {"weights": "BF16", "activations": "BF16", "scaling": "none"},
    "fp8": {"weights": "FP8 E4M3", "activations": "FP8 E4M3",
            "scaling": "frozen training-only scales; record granularity and rounding"},
    "int8": {"weights": "signed INT8", "activations": "signed INT8",
             "scaling": "symmetric; record calibration, granularity, zero point and rounding"},
    "fp4": {"weights": "FP4 E2M1", "activations": "FP4 E2M1",
            "scaling": "NVFP4 or MXFP4; record block size, scale dtype and global scale"},
    "int4": {"weights": "signed INT4", "activations": "signed INT4",
             "scaling": "record calibration, granularity, zero point and rounding; W4A4 required"},
}
FORMAT_TOKENS = {
    "fp16": ("half", "fp16", "float16"),
    "bf16": ("bf16", "bfloat16"),
    "fp8": ("fp8", "e4m3", "float8"),
    "int8": ("int8",),
    "fp4": ("fp4", "e2m1"),
    "int4": ("int4",),
}


def checked_json(path, expected_sha256=None):
    path = Path(path)
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Precision evidence changed: " + str(path))
    return json.loads(path.read_text()), {"path": str(path), "sha256": digest}


def inspect_weighted_layers(details, tier):
    """Preserve operand formats; typed activations alone do not prove weight/accumulator types."""
    if tier not in PRECISIONS:
        raise ValueError("Unknown precision tier")
    rows = []
    for layer in details.get("Layers", []):
        kind = str(layer.get("LayerType", "")).lower()
        if not any(token in kind for token in ("convolution", "correlation", "gemm")):
            continue
        inputs = [str(item.get("Format/Datatype", "")) for item in layer.get("Inputs", [])]
        outputs = [str(item.get("Format/Datatype", "")) for item in layer.get("Outputs", [])]
        observed = any(any(token in fmt.lower() for token in FORMAT_TOKENS[tier]) for fmt in inputs)
        rows.append({"name": layer.get("Name", "unnamed"), "layer_type": layer.get("LayerType"),
                     "input_formats": inputs, "output_formats": outputs,
                     "tactic": layer.get("TacticName"),
                     "requested_operand_format_observed": observed,
                     "weight_precision": "not independently verified",
                     "accumulator_precision": "not independently verified",
                     "native_instruction_proof": "not supplied by engine inspector"})
    return rows



def weighted_operator_key(kernel):
    """Canonical identity shared by executed kernel evidence and the contract."""
    if kernel.get("logical_operator"):
        return kernel["logical_operator"]
    if kernel.get("component") == "sparse":
        return "backbone_3d." + kernel["logical_range"]
    if kernel.get("component") == "deconv_gemm":
        return "backbone_2d." + kernel["logical_range"]
    if kernel.get("component") == "dense_conv" and kernel.get("engine_layer"):
        return "backbone_2d." + kernel["logical_range"] + "/" + kernel["engine_layer"]
    raise ValueError("Accumulator evidence has no logical operator identity")


def validate_accumulator_contract(cell, require_review=False):
    """Separate matrix accumulation from output precision; never extrapolate a capture."""
    scalar = cell.get("accumulator_precision")
    entries = cell.get("operator_accumulators")
    allowed = {"FP16", "BF16", "FP32", "INT32"}
    if scalar not in allowed | {"per_operator"}:
        raise ValueError("Accumulator precision must be identified separately from output")
    expected_count = cell.get("weighted_operator_count")
    if (not isinstance(entries, list) or not entries
            or type(expected_count) is not int or expected_count <= 0 or len(entries) != expected_count):
        raise ValueError("Accumulator map requires complete weighted operator coverage")
    names = [entry.get("logical_operator") for entry in entries]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Accumulator map contains missing or duplicate operators")
    policy = cell.get("accumulator_policy", {})
    if (policy.get("selection") not in ("fixed", "backend_tactic")
            or policy.get("evidence_scope") != "captured_training_frames"
            or policy.get("shape_generalization") != "not established"
            or not policy.get("captured_frames")):
        raise ValueError("Accumulator evidence scope/tactic policy must be explicit")
    if require_review and policy.get("review") != "passed":
        raise ValueError("Accumulator shape/tactic policy remains unreviewed")
    observed, frames, reports = set(), set(), {}
    for entry in entries:
        precisions = entry.get("matrix_accumulator_precisions")
        if (not isinstance(precisions, list) or not precisions or len(set(precisions)) != len(precisions)
                or not set(precisions) <= allowed):
            raise ValueError("Unknown matrix accumulator precision")
        identity = entry.get("evidence", {})
        if not identity.get("path") or not identity.get("sha256"):
            raise ValueError("Accumulator instruction evidence provenance missing")
        key = (identity["path"], identity["sha256"])
        if key not in reports:
            proof, _ = checked_json(*key)
            if (proof.get("status") != "passed" or proof.get("pipeline") != cell["pipeline"]
                    or proof.get("dataset") != cell["dataset"] or proof.get("precision") != cell["precision"]):
                raise ValueError("Accumulator proof differs from configuration/precision")
            reports[key] = proof
        proof = reports[key]
        matches = [kernel for kernel in proof.get("kernels", [])
                   if weighted_operator_key(kernel) == entry["logical_operator"]]
        if len(matches) != 1:
            raise ValueError("Accumulator operator missing/duplicated in instruction proof")
        kernel = matches[0]
        actual = kernel.get("matrix_accumulator_precisions", [kernel.get("accumulator_precision")])
        if (set(actual) != set(precisions) or not kernel.get("executed_native_instruction_sites")
                or kernel.get("native_instruction_execution_sum", 0) <= 0):
            raise ValueError("Accumulator types require matching executed instruction evidence")
        if entry.get("frame") != proof.get("frame") or not entry.get("frame"):
            raise ValueError("Accumulator capture-frame identity mismatch")
        observed.update(precisions)
        frames.add(entry["frame"])
    if frames != set(policy["captured_frames"]) or len(frames) != len(policy["captured_frames"]):
        raise ValueError("Accumulator captured-frame coverage mismatch")
    if scalar != "per_operator" and observed != {scalar}:
        raise ValueError("Uniform accumulator claim disagrees with per-operator evidence")

def require_precision_contract(path, inventory_path):
    report, _ = checked_json(path)
    if (report.get("contract_version") != CONTRACT_VERSION
            or report.get("inventory", {}).get("sha256") != sha256(inventory_path)
            or not report.get("phase_b_ready")
            or report.get("contract_review") != "passed"):
        raise ValueError("Precision contract is incomplete or unreviewed; refusing Phase B measurements")
    expected = {(s["id"], tier) for s in CONFIGURATIONS for tier in PRECISIONS}
    cells = report.get("cells", [])
    actual = [(c["configuration"], c["precision"]) for c in cells]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Precision contract requires exactly the complete 24-cell grid")
    for cell in cells:
        if (not cell.get("study_ready") or cell.get("blockers")
                or not cell.get("evidence") or not cell.get("claim_class")):
            raise ValueError("Incomplete precision contract cell")
        if cell["claim_class"] not in (
                "native_backbone_all_weighted", "native_backbone_with_reviewed_fallbacks"):
            raise ValueError("Typed, simulated or weight-only evidence is not a reviewed native contract")
        acceptance = cell.get("acceptance", {})
        required = ("coverage", "native_arithmetic", "accumulator", "accuracy",
                    "normalization", "fallback_policy", "production_boundary")
        if any(acceptance.get(key) != "passed" for key in required):
            raise ValueError("Precision contract acceptance evidence is incomplete")
        validate_accumulator_contract(cell, require_review=True)
        if cell.get("requested_semantics") != TIER_DEFINITIONS[cell["precision"]]:
            raise ValueError("Precision tier semantics differ from frozen contract")
        for evidence in cell["evidence"]:
            checked_json(evidence["path"], evidence["sha256"])
        if cell.get("engine") and sha256(Path(cell["engine"]["path"])) != cell["engine"]["sha256"]:
            raise ValueError("Contract engine changed")
    if not report.get("implementation_sha256"):
        raise ValueError("Precision contract implementation provenance missing")
    for name, digest in report["implementation_sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError("Precision contract implementation changed")
    return report
