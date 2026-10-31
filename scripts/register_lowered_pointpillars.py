"""Register the W3 lowered PointPillars FP4 cells in the active five-tier inventory.

FP4 dispatches through the lowered-GEMM family and compares only against that
family's own lowered FP16 (decision D1). Every other cell is carried over
unchanged from the prior inventory.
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
from src.pipeline.lowered_backends import FACTORY, LOWERED_FAMILIES, verified_lowered_family
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

ROOT = Path("experiments/phase_a_setup")
REVIEW = ROOT / "2026-10-30-pp-lowered-family-review/review.json"


def register(spec, output):
    rule, dataset = LOWERED_FAMILIES[spec["id"]], spec["dataset"]
    accuracy_path = ROOT / ("2026-10-30-pp-" + dataset + "-lowered-accuracy/accuracy.json")
    accuracy, _ = verify_record(accuracy_path)
    setup, _ = verify_record(accuracy["setup_path"], accuracy["setup_sha256"])
    evidence = {"review": identity(REVIEW), "accuracy": identity(accuracy_path), "setup": identity(accuracy["setup_path"])}
    for tier in rule["precisions"]:
        evidence["proof_" + tier] = identity(ROOT / ("2026-10-30-pp-" + dataset + "-lowered-instructions")
                                             / (dataset + "-" + tier) / "proof.json")
    family = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "kind": "registered_lowered_matched_family", "factory": FACTORY,
        "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": dataset,
        "precisions": rule["precisions"], "backend": rule["backend"],
        "checkpoint_sha256": spec["checkpoint_sha256"], "config_sha256": spec["config_sha256"],
        "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
        "openpcdet_commit": OPENPCDET_COMMIT, "manifest_path": setup["manifest_path"],
        "manifest_sha256": setup["manifest_sha256"], "calibration_ids": setup["calibration_ids"],
        "weighted_operators_per_tier": 19, "weighted_fallbacks": [], "evidence": evidence,
        "normalization": setup["normalization"],
        "comparison_policy": "Each tier compares only against this family's own FP16 baseline",
        "phase_b_ready": False, "measurement_contract_review": "pending", "study_results": False,
        "implementation_sha256": {str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/lowered_backends.py"), Path("src/pipeline/lowered_family.py"),
            Path("src/pipeline/matrix_lowering.py"), Path("src/pipeline/precision_contract.py"))},
    }
    folder = output / (spec["id"] + "-lowered_family")
    folder.mkdir(parents=True)
    path = folder / "family.json"
    path.write_text(json.dumps(family, indent=2) + "\n")
    for tier in rule["precisions"]:
        verified_lowered_family(path, sha256(path), spec, tier)
    return path, family, accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "2026-10-29-pointpillars-family-registration/inventory.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    previous, previous_identity = checked_json(args.inventory)
    validate_active_inventory(previous)
    inventory = copy.deepcopy(previous)
    args.output.mkdir(parents=True)
    registrations = []
    for spec in (s for s in CONFIGURATIONS if s["pipeline"] == "pointpillars"):
        entry = next(e for e in inventory["configs"] if e["id"] == spec["id"])
        if entry["precision"]["fp4"]["status"] == "passed":
            raise ValueError("FP4 already registered; a new review is required")
        path, family, accuracy = register(spec, args.output)
        ident = identity(path)
        cell = {
            "status": "passed", "source": str(path), "source_sha256": ident["sha256"],
            "family": ident, "backend": family["backend"], "native_weighted_operators": 19,
            "weighted_fallbacks": [],
            "calibration": {"ids": family["calibration_ids"], "frames": 100, "role": "frozen training only"},
            "accuracy": {"status": "passed", "source": family["evidence"]["accuracy"]["path"],
                         "source_sha256": family["evidence"]["accuracy"]["sha256"],
                         "frames": accuracy["frames"], "precision": "fp4"},
            "matched_fp16": {"family": ident, "precision": "fp16"},
            "scope": "Complete native execution/accuracy registration; full measurement contract remains unreviewed"}
        if spec["dataset"] == "nuscenes":
            cell["data_manifest"] = family["manifest_path"]
        entry["precision"]["fp4"] = cell
        entry["all_native_tiers_verified"] = all(entry["precision"][t]["status"] == "passed" for t in ACTIVE_PRECISIONS)
        registrations.append({"configuration": spec["id"], "precision": "fp4", "family": ident})
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    if len(missing) != 6:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), kind="registered_backend_execution_inventory",
        prior_inventory=previous_identity, phase_b_ready=False, phase_a_review="pending",
        execution_validated_cells=14, reviewed_measurement_contract_cells=0, missing_complete_paths=missing,
        family_registration=previous.get("family_registration", []) + registrations,
        blockers=["Six active complete native backends remain missing",
                  "All 20 active measurement contracts and explicit A5 review remain required"],
        implementation_sha256={str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/active_backends.py"), Path("src/pipeline/lowered_backends.py"),
            Path("src/pipeline/active_scope.py"), Path("src/pipeline/lowered_family.py"))})
    inventory["notes"].append("PointPillars FP4 dispatches through the lowered-GEMM family (W3) with its own "
                              "lowered FP16 baseline; the planner must add that matched FP16 job.")
    validate_active_inventory(inventory)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"registered_pointpillars_fp4_cells": len(registrations), "missing_paths": len(missing),
                      "execution_validated_cells": 14, "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
