"""Five-tier acceptance uses the original per-operator and provenance rules."""
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS, require_scope_identity, validate_active_inventory
from src.pipeline.precision_contract import (CONTRACT_VERSION, TIER_DEFINITIONS,
    checked_json, validate_accumulator_contract)

def require_active_precision_contract(path, inventory_path):
    report, _ = checked_json(path)
    inventory, _ = checked_json(inventory_path)
    validate_active_inventory(inventory)
    require_scope_identity(report)
    if (report.get("contract_version") != CONTRACT_VERSION
            or report.get("inventory", {}).get("sha256") != sha256(inventory_path)
            or not report.get("phase_b_ready") or report.get("contract_review") != "passed"):
        raise ValueError("Precision contract is incomplete or unreviewed; refusing Phase B measurements")
    expected = {(s["id"], tier) for s in CONFIGURATIONS for tier in ACTIVE_PRECISIONS}
    cells = report.get("cells", [])
    actual = [(c["configuration"], c["precision"]) for c in cells]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Active precision contract requires exactly the complete 20-cell grid")
    specs = {s["id"]: s for s in CONFIGURATIONS}
    for cell in cells:
        spec = specs[cell["configuration"]]
        if (cell.get("pipeline"), cell.get("dataset")) != (spec["pipeline"], spec["dataset"]):
            raise ValueError("Contract cell differs from its configuration")
        if (not cell.get("study_ready") or cell.get("blockers")
                or not cell.get("evidence") or not cell.get("claim_class")):
            raise ValueError("Incomplete precision contract cell")
        if cell["claim_class"] not in (
                "native_backbone_all_weighted", "native_backbone_with_reviewed_fallbacks"):
            raise ValueError("Typed, simulated or weight-only evidence is not a reviewed native contract")
        required = ("coverage", "native_arithmetic", "accumulator", "accuracy",
                    "normalization", "fallback_policy", "production_boundary")
        if any(cell.get("acceptance", {}).get(key) != "passed" for key in required):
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
