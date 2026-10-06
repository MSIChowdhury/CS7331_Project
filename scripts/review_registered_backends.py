"""Freeze registry/schema integration evidence without approving Phase B."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS
from src.pipeline.precision_contract import CONTRACT_VERSION, checked_json, require_precision_contract, validate_accumulator_contract
from src.pipeline.study_backends import verified_second_family


def source_check(record):
    for name, expected in record.get("implementation_sha256", {}).items():
        if sha256(Path(name)) != expected:
            raise ValueError("Current integration evidence implementation changed: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = Path("experiments")
    paths = {
        "inventory": base / "phase_a_setup/2026-10-05-second-registered-family/inventory.json",
        "contract": base / "phase_b_setup/2026-10-05-registered-contract-v2/contract.json",
        "smoke": base / "phase_b_setup/2026-10-05-registered-family-smoke/run.json",
        "operators": base / "phase_b_setup/2026-10-05-registered-operator-audit/operators.json",
        "plan": base / "phase_b_setup/2026-10-05-registered-family-plan/run.json",
        "measurement_gate": base / "phase_b_setup/2026-10-05-registered-measurement-gate/run.json",
    }
    records, evidence = {}, {}
    for name, path in paths.items():
        records[name], evidence[name] = checked_json(path)
        source_check(records[name])
    inventory, contract, smoke, operators, plan, gate = (records[key] for key in paths)
    spec = next(item for item in CONFIGURATIONS if item["id"] == "second_kitti")
    entry = next(item for item in inventory["configs"] if item["id"] == spec["id"])
    family_identity = entry["precision"]["int8"]["family"]
    family, family_records = verified_second_family(
        family_identity["path"], family_identity["sha256"], spec,
        entry["precision"]["int8"]["data_manifest"], "int8")
    evidence["family"] = family_identity
    available = {(entry["id"], tier) for entry in inventory["configs"] for tier in PRECISIONS
                 if entry["precision"][tier]["status"] == "passed"}
    expected_grid = {(spec["id"], tier) for spec in CONFIGURATIONS for tier in PRECISIONS}
    if (len(available) != 12 or inventory["phase_b_ready"] or inventory["phase_a_review"] == "passed"
            or {(cell["configuration"], cell["precision"]) for cell in contract["cells"]} != expected_grid
            or len(contract["cells"]) != 24 or contract["contract_version"] != CONTRACT_VERSION
            or contract["inventory"]["sha256"] != evidence["inventory"]["sha256"]
            or contract["study_ready_cells"] != 0 or contract["phase_b_ready"]):
        raise ValueError("Registry/contract counts or full-study gate changed")
    if (smoke["status"] != "passed" or smoke["study_results"]
            or smoke["inventory_sha256"] != evidence["inventory"]["sha256"] or len(smoke["checks"]) != 24):
        raise ValueError("Complete registered-path smoke missing")
    counts = Counter((row["configuration"], row["precision"]) for row in smoke["checks"])
    if set(counts) != available or any(count != 2 for count in counts.values()):
        raise ValueError("Exactly two checks for each registered path required")
    for row in smoke["checks"]:
        if not row["native_forward_equivalent"] or not row["isolated_nms_equivalent"]:
            raise ValueError("Registered forward/NMS equivalence failed")
        if row["configuration"] == "dsvt_kitti" and not row["numerical_check"]["encoder_override_removed"]:
            raise ValueError("DSVT diagnostic override leaked")
    for tier in ("fp16", "int8"):
        job = next(job for job in smoke["executed_jobs"] if job["configuration"] == "second_kitti"
                   and job["precision"] == tier)
        if job["precision_evidence"]["family"] != family_identity:
            raise ValueError("Smoke used the historical/provisional SECOND factory")
        cell = next(cell for cell in contract["cells"] if cell["configuration"] == "second_kitti"
                    and cell["precision"] == tier)
        validate_accumulator_contract(cell)
        if (cell["weighted_operator_count"] != 26 or cell["requested_operand_operator_count"] != 26
                or cell["fallback_operator_count"] != 0 or cell["claim_class"] != "native_backbone_all_weighted"):
            raise ValueError("Registered SECOND arithmetic coverage mismatch")
        try:
            validate_accumulator_contract(cell, require_review=True)
        except ValueError as exc:
            if "unreviewed" not in str(exc):
                raise
        else:
            raise ValueError("Captured-shape policy was promoted without formal review")
    if (operators["status"] != "passed" or operators["study_results"] or len(operators["configurations"]) != 4
            or any(row["status"] != "passed" or len(row["frames"]) != 3 for row in operators["configurations"])):
        raise ValueError("Current four-config operator census incomplete")
    if len(plan["jobs"]) != 24 or sum(job["setup_smoke_ready"] for job in plan["jobs"]) != 12:
        raise ValueError("Full grid/registered readiness plan incomplete")
    if (gate["status"] != "blocked" or gate["study_results"]
            or gate["inventory_sha256"] != evidence["inventory"]["sha256"]
            or "Phase A prerequisites" not in gate["error"]["message"]):
        raise ValueError("Actual measurement CLI did not refuse the incomplete study")
    try:
        require_precision_contract(paths["contract"], paths["inventory"])
    except ValueError as exc:
        contract_refusal = str(exc)
    else:
        raise ValueError("The incomplete full-grid contract passed the measurement gate")
    tests = Path("experiments/phase_a_setup/2026-10-05-second-registered-family/full-tests.txt")
    text = tests.read_text()
    match = re.search(r"(?m)^(\d+) passed(?:, \d+ warnings)? in ", text)
    if match is None or int(match.group(1)) != 147 or re.search(r"(?m)^\d+ failed", text):
        raise ValueError("Final full regression run incomplete")
    evidence["tests"] = {"path": str(tests), "sha256": sha256(tests)}
    mixed = [cell for cell in contract["cells"] if cell["execution_validated"] and cell["fallback_operator_count"]]
    if len(mixed) != 6:
        raise ValueError("Existing PointPillars fallback disclosure changed")
    args.output.mkdir(parents=True)
    matrix = paths["contract"].parent / "coverage.csv"
    destination = Path("results/csvs/phase_b_precision_readiness.csv")
    shutil.copy2(matrix, destination)
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "registry_and_schema_verified_phase_b_blocked", "phase_b_ready": False,
        "scope": "Original four configurations/six tiers; no new training or precision selection",
        "evidence": evidence, "contract_version": CONTRACT_VERSION,
        "registered_execution_cells": 12, "unavailable_execution_cells": 12,
        "reviewed_measurement_contract_cells": 0, "smoke_checks": 24,
        "reference_operator_audit_frames": 12, "tests_passed": 147,
        "second_weighted_native_operators_each_tier": 26,
        "second_fp16_accumulator_counts": family_records["fp16_instructions"]["matrix_accumulator_operator_counts"],
        "second_int8_accumulator_counts": {"INT32": 26},
        "accumulator_policy": "Captured training shape only; native tactic/shape generalization not established, formal policy review pending",
        "measurement_cli_refused": True, "contract_gate_refusal": contract_refusal,
        "second_accuracy": family_records["paired_review"]["accuracy"],
        "remaining_execution_paths": inventory["missing_complete_paths"],
        "registered_mixed_pointpillars_cells": [
            {"configuration": cell["configuration"], "precision": cell["precision"],
             "requested_weighted_operators": cell["requested_operand_operator_count"],
             "total_weighted_operators": cell["weighted_operator_count"],
             "weighted_fp16_fallbacks": cell["fallback_operator_count"]} for cell in mixed],
        "results": {"path": str(destination), "sha256": sha256(destination)},
        "latency": "not benchmarked", "energy": "not measured", "observations": "not evaluated",
        "remaining": [
            "Close the six existing PointPillars lower-precision paths' weighted FP16 fallbacks",
            "Implement/validate the twelve unavailable execution paths with matched native evidence",
            "Review bounded accumulator/comparison policies for every cell and A5 before Phase B"
        ],
        "implementation_sha256": {str(Path(__file__)): sha256(Path(__file__))}
    }
    (args.output / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "registered_execution_cells", "tests_passed", "smoke_checks", "phase_b_ready")}), flush=True)


if __name__ == "__main__":
    main()
