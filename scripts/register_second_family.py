"""Register the frozen SECOND pair for setup smoke; retain the 24-cell study gate."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, PRECISIONS, check_artifact
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record, verified_second_family


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path(
        "experiments/phase_a_setup/2026-10-04-native-validated-inventory/inventory.json"))
    parser.add_argument("--review", type=Path, default=Path(
        "experiments/phase_a_setup/2026-10-05-second-paired-contract-review/review.json"))
    parser.add_argument("--manifest", type=Path, default=Path(
        "experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    previous, previous_identity = checked_json(args.inventory)
    pair, pair_identity = verify_record(args.review)
    if pair.get("kind") != "prepared_matched_backend_contract" or pair.get("factory") != "SecondMatchedGemmBackend":
        raise ValueError("Expected the validated paired baseline, not the superseded FP16 prototype")
    evidence = {**pair["evidence"], "paired_review": pair_identity}
    records = {name: verify_record(identity["path"], identity["sha256"])[0] for name, identity in evidence.items()}
    setup = records["setup"]
    # Offline registration checks the exact cached calibration tensors once.
    # They are not dependencies of each inference call; frozen engines/scales are.
    tensors = dict(setup["input_tensor_sha256"])
    for block in setup["blocks"]:
        for key in ("calibration_input_sha256", "int8_training_output_sha256"):
            for filename, digest in block[key].items():
                if filename in tensors and tensors[filename] != digest:
                    raise ValueError("Calibration tensor has inconsistent identities")
                tensors[filename] = digest
    for filename, digest in tensors.items():
        if sha256(Path(filename)) != digest:
            raise ValueError("Frozen calibration tensor changed: " + filename)
    spec = next(item for item in CONFIGURATIONS if item["id"] == "second_kitti")
    family = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "kind": "registered_second_matched_family", "factory": "SecondMatchedGemmBackend",
        "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
        "precisions": ["fp16", "int8"], "checkpoint_sha256": spec["checkpoint_sha256"],
        "config_sha256": spec["config_sha256"], "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
        "openpcdet_commit": OPENPCDET_COMMIT, "manifest_sha256": sha256(args.manifest),
        "calibration_ids": setup["calibration_ids"], "weighted_operators_per_tier": 26,
        "weighted_fallbacks": [], "evidence": evidence,
        "normalization": pair["normalization"], "comparison_policy": pair["comparison_policy"],
        "accumulator_scope": pair["accumulator_scope"],
        "cached_calibration_tensor_count_verified": len(tensors),
        "phase_b_ready": False, "measurement_contract_review": "pending", "study_results": False,
        "implementation_sha256": {str(path): sha256(path) for path in (
            Path(__file__).relative_to(Path.cwd()), Path("src/pipeline/study_backends.py"),
            Path("src/pipeline/precision_contract.py"), Path("scripts/run_phase_b.py"))}
    }
    args.output.mkdir(parents=True)
    family_path = args.output / "family.json"
    family_path.write_text(json.dumps(family, indent=2) + "\n")
    family_sha = sha256(family_path)
    verified_second_family(family_path, family_sha, spec, args.manifest, "fp16")
    inventory = copy.deepcopy(previous)
    for entry in inventory["configs"]:
        if entry["id"] != spec["id"]:
            continue
        entry["historical_precision_before_family_registration"] = copy.deepcopy(entry["precision"])
        for precision in ("fp16", "int8"):
            entry["precision"][precision] = {
                "status": "passed", "source": str(family_path), "source_sha256": family_sha,
                "family": {"path": str(family_path), "sha256": family_sha},
                "backend": "spconv/TRT-blocks/GEMM-deblocks", "data_manifest": str(args.manifest),
                "native_weighted_operators": 26, "weighted_fallbacks": [],
                "calibration": {"ids": setup["calibration_ids"], "frames": 100, "role": "frozen training only"},
                "accuracy": {"status": "passed", "source": evidence["accuracy"]["path"],
                             "source_sha256": evidence["accuracy"]["sha256"], "frames": 3769, "precision": precision},
                "scope": "Complete native execution/accuracy registration; full measurement contract remains unreviewed"
            }
        entry["all_native_tiers_verified"] = all(entry["precision"][tier]["status"] == "passed" for tier in PRECISIONS)
    inventory["baseline_accuracy"]["second_kitti"] = {
        "status": "passed", "source": evidence["accuracy"]["path"], "source_sha256": evidence["accuracy"]["sha256"],
        "frames": 3769, "precision": "fp16", "factory": "SecondMatchedGemmBackend",
        "Car_moderate_strict_3d_AP_R11_percent": records["accuracy"]["tiers"]["fp16"]["ap_r11_3d_strict"]["Car"]["moderate"]
    }
    missing = [{"configuration": entry["id"], "precision": tier} for entry in inventory["configs"]
               for tier in PRECISIONS if entry["precision"][tier]["status"] != "passed"]
    if len(missing) != 12:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), kind="registered_backend_execution_inventory",
        prior_inventory=previous_identity, family_registration={"path": str(family_path), "sha256": family_sha},
        phase_b_ready=False, phase_a_review="pending", execution_validated_cells=12,
        reviewed_measurement_contract_cells=0, missing_complete_paths=missing,
        blockers=["12 complete native precision paths remain unimplemented/unverified",
                  "Six registered PointPillars non-FP16 paths still contain weighted FP16 fallbacks",
                  "All 24 measurement contracts and the A5 review remain required"],
        implementation_sha256=family["implementation_sha256"])
    inventory["notes"].append("SECOND FP16 and INT8 now dispatch through the frozen matched backend family; historical baseline retained.")
    for entry in inventory["configs"]:
        for artifact in entry["artifacts"].values():
            if check_artifact(artifact["path"], artifact["expected_sha256"])["status"] != "passed":
                raise ValueError("Pinned inventory artifact changed")
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"registered_execution_cells": 12, "missing_paths": 12,
                      "matched_second_tiers": ["fp16", "int8"], "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
