"""Register a lowered KITTI raw-frame family's missing cells in the active inventory (W4 SECOND, W5 DSVT).

Only cells the prior inventory does not already pass are registered; each
compares only against this family's own lowered FP16 (decision D1). Every
other cell is carried over unchanged.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts.register_pointpillars_families import identity
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.lowered_backends import FACTORY
from src.pipeline.lowered_kitti_backends import KIND, RULES, verified_lowered_kitti_family
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=tuple(RULES), required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--accuracy", type=Path, required=True)
    parser.add_argument("--proofs", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = next(s for s in CONFIGURATIONS if s["id"] == args.configuration)
    rule = RULES[spec["id"]]
    previous, previous_identity = checked_json(args.inventory)
    validate_active_inventory(previous)
    inventory = copy.deepcopy(previous)
    entry = next(e for e in inventory["configs"] if e["id"] == spec["id"])
    new_tiers = [t for t in rule["precisions"] if t != "fp16" and entry["precision"][t]["status"] != "passed"]
    if not new_tiers:
        raise ValueError("No missing cells for this family")
    accuracy, _ = verify_record(args.accuracy)
    setup, _ = verify_record(accuracy["setup_path"], accuracy["setup_sha256"])
    evidence = {"review": identity(args.review), "accuracy": identity(args.accuracy), "setup": identity(accuracy["setup_path"])}
    for tier in rule["precisions"]:
        evidence["proof_" + tier] = identity(args.proofs / ("kitti-" + tier) / "proof.json")
    family = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed", "kind": KIND, "factory": FACTORY,
        "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": "kitti",
        "precisions": rule["precisions"], "backend": rule["backend"],
        "checkpoint_sha256": spec["checkpoint_sha256"], "config_sha256": spec["config_sha256"],
        "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
        "openpcdet_commit": OPENPCDET_COMMIT, "manifest_path": setup["manifest_path"],
        "manifest_sha256": setup["manifest_sha256"], "calibration_ids": setup["calibration_ids"],
        "weighted_operators_per_tier": rule["operators"], "weighted_fallbacks": [], "evidence": evidence,
        "normalization": setup["normalization"],
        "comparison_policy": "Each tier compares only against this family's own FP16 baseline",
        "phase_b_ready": False, "measurement_contract_review": "pending", "study_results": False,
        "implementation_sha256": {str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/lowered_kitti_backends.py"), Path("src/pipeline/lowered_family.py"),
            Path("src/pipeline/matrix_lowering.py"), Path("src/pipeline/sparse_lowering.py"),
            Path("src/pipeline/precision_contract.py"))},
    }
    args.output.mkdir(parents=True)
    folder = args.output / (spec["id"] + "-lowered_family")
    folder.mkdir()
    path = folder / "family.json"
    path.write_text(json.dumps(family, indent=2) + "\n")
    for tier in rule["precisions"]:
        verified_lowered_kitti_family(path, sha256(path), spec, tier)
    ident = identity(path)
    registrations = []
    for tier in new_tiers:
        entry["precision"][tier] = {
            "status": "passed", "source": str(path), "source_sha256": ident["sha256"], "family": ident,
            "backend": rule["backend"], "native_weighted_operators": rule["operators"], "weighted_fallbacks": [],
            "calibration": {"ids": family["calibration_ids"], "frames": 100, "role": "frozen training only"},
            "accuracy": {"status": "passed", "source": evidence["accuracy"]["path"],
                         "source_sha256": evidence["accuracy"]["sha256"], "frames": accuracy["frames"], "precision": tier},
            "matched_fp16": {"family": ident, "precision": "fp16"},
            "scope": "Complete native execution/accuracy registration; full measurement contract remains unreviewed"}
        registrations.append({"configuration": spec["id"], "precision": tier, "family": ident})
    entry["all_native_tiers_verified"] = all(entry["precision"][t]["status"] == "passed" for t in ACTIVE_PRECISIONS)
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    validated = 20 - len(missing)
    if validated != previous["execution_validated_cells"] + len(new_tiers):
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), kind="registered_backend_execution_inventory",
        prior_inventory=previous_identity, phase_b_ready=False, phase_a_review="pending",
        execution_validated_cells=validated, reviewed_measurement_contract_cells=0, missing_complete_paths=missing,
        family_registration=previous.get("family_registration", []) + registrations,
        blockers=([str(len(missing)) + " active complete native backends remain missing"] if missing else [])
                 + ["All 20 active measurement contracts and explicit A5 review remain required"],
        implementation_sha256={str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/active_backends.py"), Path("src/pipeline/lowered_backends.py"),
            Path("src/pipeline/lowered_kitti_backends.py"), Path("src/pipeline/active_scope.py"),
            Path("src/pipeline/lowered_family.py"))})
    inventory["notes"].append(spec["id"] + " " + "/".join(t.upper() for t in new_tiers) + " dispatch through the "
                              "lowered-GEMM family with its own lowered FP16 baseline; the planner must add that matched FP16 job.")
    validate_active_inventory(inventory)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"configuration": spec["id"], "registered": new_tiers, "missing_paths": len(missing),
                      "execution_validated_cells": validated, "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
