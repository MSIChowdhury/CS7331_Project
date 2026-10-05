"""Precision semantics and fail-closed provenance checks for Phase B."""
import json
from pathlib import Path

from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS

CONTRACT_VERSION = 1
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
        if cell.get("accumulator_precision") not in ("FP32", "INT32", "FP16", "BF16"):
            raise ValueError("Accumulator precision must be identified separately from output")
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
