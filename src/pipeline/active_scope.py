"""Approved active study scope; frozen six-tier modules remain historical."""
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.precision_contract import checked_json

ACTIVE_PRECISIONS = ("fp16", "bf16", "fp8", "int8", "fp4")
SCOPE_PATH = Path("experiments/phase_a_setup/2026-10-07-five-native-scope/approval.json")
SCOPE_SHA256 = "6b545488de6b4a81c0135bc98862085267eb15623be72426e859fb0bf7ef27de"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

def approved_scope():
    record, _ = checked_json(REPOSITORY_ROOT / SCOPE_PATH, SCOPE_SHA256)
    expected = {s["id"] for s in CONFIGURATIONS}
    if (record.get("status") != "approved" or record.get("scope_id") != "bmq-five-native-2026-10-07"
            or record.get("scope_version") != 1 or tuple(record.get("precisions", [])) != ACTIVE_PRECISIONS
            or len(record.get("configurations", [])) != 4 or set(record["configurations"]) != expected
            or record.get("required_cells") != 20 or record.get("emulation_approved") is not False
            or record.get("authorization", {}).get("instruction") != "Okay go with 5 native tiers"):
        raise ValueError("Active scope differs from the explicit five-native-tier approval")
    return record, {"path": str(SCOPE_PATH), "sha256": SCOPE_SHA256}

def require_scope_identity(record):
    _, identity = approved_scope()
    if record.get("scope") != identity:
        raise ValueError("Active evidence lacks the exact approved scope identity")
    return identity

def validate_active_inventory(inventory):
    require_scope_identity(inventory)
    specs = {s["id"]: s for s in CONFIGURATIONS}
    entries = inventory.get("configs", [])
    if (len(entries) != 4 or {e.get("id") for e in entries} != set(specs)
            or inventory.get("active_precisions") != list(ACTIVE_PRECISIONS)
            or inventory.get("required_measurement_contract_cells") != 20):
        raise ValueError("Active inventory requires the four-config, five-tier, 20-cell scope")
    for entry in entries:
        spec = specs[entry["id"]]
        if ((entry["pipeline"], entry["dataset"]) != (spec["pipeline"], spec["dataset"])
                or set(entry.get("precision", {})) != set(ACTIVE_PRECISIONS)):
            raise ValueError("Active inventory has missing, extra or mismatched precision cells")
    return inventory

def require_active_study_gate(inventory):
    validate_active_inventory(inventory)
    if (not inventory.get("phase_b_ready") or inventory.get("blockers")
            or inventory.get("phase_a_review") != "passed"):
        raise ValueError("All 20 active cells and A5 review are required before Phase B measurements")
