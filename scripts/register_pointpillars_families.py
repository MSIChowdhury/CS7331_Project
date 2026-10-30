"""Register matched PointPillars families in the active five-tier inventory.

FP16/BF16/FP8 dispatch through the level-1 matched floating family; INT8
dispatches through the matched GEMM family and keeps that family's own FP16
baseline (per-family baselines, approved 2026-10-29). Historical engines with
weighted FP16 fallbacks stay on disk but leave the active inventory.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_backends import POINTPILLARS_FAMILIES, verified_pointpillars_family
from src.pipeline.active_scope import ACTIVE_PRECISIONS, validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

ROOT = Path("experiments/phase_a_setup")
SOURCES = {
    "visible_pointpillars_from_setup": {
        "review": ROOT / "2026-10-07-visible-family-review/review.json",
        "accuracy": ROOT / "2026-10-07-pp-{dataset}-visible-accuracy/accuracy.json",
        "proof": ROOT / "2026-10-07-visible-family-proof/{dataset}-{tier}/proof.json"},
    "pointpillars_gemm_from_setup": {
        "review": ROOT / "2026-10-05-pp-gemm-review/review.json",
        "accuracy": ROOT / "2026-10-05-pp-{dataset}-gemm-accuracy/accuracy.json",
        "proof": ROOT / "2026-10-05-pp-gemm-instructions/{dataset}_{tier}/proof.json"},
}
TIER_FAMILY = {"fp16": "visible_pointpillars_from_setup", "bf16": "visible_pointpillars_from_setup",
               "fp8": "visible_pointpillars_from_setup", "int8": "pointpillars_gemm_from_setup"}


def identity(path):
    return {"path": str(path), "sha256": sha256(Path(path))}


def register(spec, factory, output):
    rule, sources = POINTPILLARS_FAMILIES[factory], SOURCES[factory]
    accuracy_path = Path(str(sources["accuracy"]).format(dataset=spec["dataset"]))
    accuracy, _ = verify_record(accuracy_path)
    setup, _ = verify_record(accuracy["setup_path"], accuracy["setup_sha256"])
    evidence = {"review": identity(sources["review"]), "accuracy": identity(accuracy_path),
                "setup": identity(accuracy["setup_path"])}
    for tier in rule["precisions"]:
        evidence["proof_" + tier] = identity(str(sources["proof"]).format(dataset=spec["dataset"], tier=tier))
    family = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "kind": "registered_pointpillars_matched_family", "factory": factory,
        "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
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
            Path("scripts/register_pointpillars_families.py"), Path("src/pipeline/active_backends.py"),
            Path("src/pipeline/study_backends.py"), Path("src/pipeline/precision_contract.py"))},
    }
    folder = output / (spec["id"] + "-" + factory.split("_from_")[0])
    folder.mkdir(parents=True)
    path = folder / "family.json"
    path.write_text(json.dumps(family, indent=2) + "\n")
    for tier in rule["precisions"]:
        verified_pointpillars_family(path, sha256(path), spec, tier)
    return path, family, accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "2026-10-07-five-native-scope/inventory.json")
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
        families = {factory: register(spec, factory, args.output) for factory in POINTPILLARS_FAMILIES}
        entry["historical_precision_before_family_registration"] = copy.deepcopy(entry["precision"])
        for tier, factory in TIER_FAMILY.items():
            path, family, accuracy = families[factory]
            ident = identity(path)
            cell = {
                "status": "passed", "source": str(path), "source_sha256": ident["sha256"],
                "family": ident, "backend": family["backend"], "native_weighted_operators": 19,
                "weighted_fallbacks": [],
                "calibration": {"ids": family["calibration_ids"], "frames": 100, "role": "frozen training only"},
                "accuracy": {"status": "passed", "source": family["evidence"]["accuracy"]["path"],
                             "source_sha256": family["evidence"]["accuracy"]["sha256"],
                             "frames": accuracy["frames"], "precision": tier},
                "matched_fp16": {"family": ident, "precision": "fp16"},
                "scope": "Complete native execution/accuracy registration; full measurement contract remains unreviewed"}
            if spec["dataset"] == "nuscenes":
                cell["data_manifest"] = family["manifest_path"]
            entry["precision"][tier] = cell
            registrations.append({"configuration": spec["id"], "precision": tier, "family": ident})
        entry["all_native_tiers_verified"] = all(
            entry["precision"][t]["status"] == "passed" for t in ACTIVE_PRECISIONS)
        path, family, accuracy = families["visible_pointpillars_from_setup"]
        inventory["baseline_accuracy"][spec["id"]] = {
            "status": "passed", "source": family["evidence"]["accuracy"]["path"],
            "source_sha256": family["evidence"]["accuracy"]["sha256"], "frames": accuracy["frames"],
            "precision": "fp16", "factory": "visible_pointpillars_from_setup"}
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    if len(missing) != 8:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), kind="registered_backend_execution_inventory",
        prior_inventory=previous_identity, phase_b_ready=False, phase_a_review="pending",
        execution_validated_cells=12, reviewed_measurement_contract_cells=0, missing_complete_paths=missing,
        family_registration=registrations,
        blockers=["Eight active complete native backends remain missing",
                  "All 20 active measurement contracts and explicit A5 review remain required"],
        implementation_sha256={str(p): sha256(p) for p in (
            Path("scripts/register_pointpillars_families.py"), Path("src/pipeline/active_backends.py"),
            Path("src/pipeline/active_scope.py"), Path("src/pipeline/study_backends.py"))})
    inventory["notes"].append("PointPillars FP16/BF16/FP8 dispatch through the level-1 matched floating "
                              "family and INT8 through the matched GEMM family with its own FP16 baseline; "
                              "historical fallback engines retained but inactive.")
    validate_active_inventory(inventory)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"registered_pointpillars_cells": len(registrations), "missing_paths": len(missing),
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
