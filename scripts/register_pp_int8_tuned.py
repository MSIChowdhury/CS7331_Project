"""Re-register the PointPillars INT8 tier with the tuned scales (STATUS 2026-11-22, Sameer approved).

Builds the tuned matched family (scripts/register_pointpillars_families.register with the tuned evidence paths), then a
new inventory and measurement contract that differ from the A5 ones only in the two PointPillars INT8 cells. Each new
contract cell is scripts/audit_w6_contract.audit_cell on the new inventory cell, plus exactly the fields the A5 review
set on the old cell (found by auditing the old cell and diffing it against the A5 contract; only review fields may
differ). Everything else, including every other cell, is copied unchanged.
  python -m scripts.register_pp_int8_tuned --review REVIEW_JSON --output DIR
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts import register_pointpillars_families as rpf
from scripts.audit_w6_contract import audit_cell
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.precision_contract import checked_json

ROOT = Path("experiments/phase_a_setup")
A5 = ROOT / "2026-11-01-a5-review"
REVIEW_FIELDS = {"study_ready", "accumulator_policy", "acceptance", "blockers"}  # what A5 changed (diffed 2026-11-22)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rpf.SOURCES["pointpillars_gemm_from_setup"] = {
        "review": args.review,
        "accuracy": ROOT / "2026-11-22-pp-{dataset}-gemm-tuned-accuracy/accuracy.json",
        "proof": ROOT / "2026-11-22-pp-gemm-tuned-instructions/{dataset}_{tier}/proof.json"}
    inventory, inventory_identity = checked_json(A5 / "inventory.json")
    validate_active_inventory(inventory)
    contract, contract_identity = checked_json(A5 / "contract.json")
    new_inventory, new_contract = copy.deepcopy(inventory), copy.deepcopy(contract)
    args.output.mkdir(parents=True)
    changes = []
    for spec in (s for s in CONFIGURATIONS if s["pipeline"] == "pointpillars"):
        path, family, accuracy = rpf.register(spec, "pointpillars_gemm_from_setup", args.output)
        ident = rpf.identity(path)
        entry = next(e for e in new_inventory["configs"] if e["id"] == spec["id"])
        old_cell = entry["precision"]["int8"]
        cell = {
            "status": "passed", "source": str(path), "source_sha256": ident["sha256"], "family": ident,
            "backend": family["backend"], "native_weighted_operators": 19, "weighted_fallbacks": [],
            "calibration": {"ids": family["calibration_ids"], "frames": 100, "role": "frozen training only",
                            "recipe": "TensorRT entropy x per-engine alpha (W3b-ext), alpha chosen on training-split frames"},
            "accuracy": {"status": "passed", "source": family["evidence"]["accuracy"]["path"],
                         "source_sha256": family["evidence"]["accuracy"]["sha256"], "frames": accuracy["frames"],
                         "precision": "int8"},
            "matched_fp16": {"family": ident, "precision": "fp16"},
            "scope": old_cell["scope"]}
        if spec["dataset"] == "nuscenes":
            cell["data_manifest"] = family["manifest_path"]
        entry["precision"]["int8"] = cell
        entry.setdefault("historical_precision_before_tuned_int8", {})["int8"] = old_cell
        index = next(i for i, c in enumerate(new_contract["cells"])
                     if c["configuration"] == spec["id"] and c["precision"] == "int8")
        reviewed = contract["cells"][index]
        old_audit = audit_cell(spec, "int8", old_cell)
        added = {k: v for k, v in reviewed.items() if old_audit.get(k) != v}
        if set(added) - REVIEW_FIELDS:
            raise ValueError(f"A5 changed non-review fields of {spec['id']}/int8: {sorted(set(added) - REVIEW_FIELDS)}")
        new_audit = audit_cell(spec, "int8", cell)
        for key in REVIEW_FIELDS:  # A5's review carries over only if the new evidence audits exactly like the old
            if new_audit.get(key) != old_audit.get(key):
                raise ValueError(f"{spec['id']}/int8: new evidence audits differently on {key}; needs its own review")
        new_cell = {**new_audit, **added}
        new_contract["cells"][index] = new_cell
        changes.append({"configuration": spec["id"], "precision": "int8", "family": ident,
                        "a5_review_fields_carried": sorted(added),
                        "arithmetic_units": new_cell["arithmetic_units"], "claim_class": new_cell["claim_class"]})
    new_inventory.update(timestamp_utc=datetime.now(timezone.utc).isoformat(), prior_inventory=inventory_identity)
    new_inventory.setdefault("notes", []).append(
        "2026-11-22: PointPillars INT8 (KITTI, nuScenes) re-registered with the tuned activation scales (W3b-ext); "
        "approved by Sameer. Other cells unchanged.")
    validate_active_inventory(new_inventory)
    inventory_path = args.output / "inventory.json"
    inventory_path.write_text(json.dumps(new_inventory, indent=2) + "\n")
    new_contract.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        inventory={"path": str(inventory_path), "sha256": sha256(inventory_path)},
                        prior_contract=contract_identity, tuned_int8_reregistration=changes)
    new_contract["implementation_sha256"] = {**contract["implementation_sha256"],
                                             "scripts/register_pp_int8_tuned.py": sha256(Path(__file__))}
    contract_path = args.output / "contract.json"
    contract_path.write_text(json.dumps(new_contract, indent=2) + "\n")
    require_active_precision_contract(contract_path, inventory_path)  # the gate scripts/run_active_study.py applies
    print(json.dumps({"inventory": str(inventory_path), "contract": str(contract_path), "changes": changes}, indent=2))


if __name__ == "__main__":
    main()
