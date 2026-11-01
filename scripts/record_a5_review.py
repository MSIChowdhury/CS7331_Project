"""Record Sameer's A5 decision on the W7 package and issue the reviewed inventory and contract (2026-11-01).

Sameer, 2026-11-01: "Accept all four as recommended, keep both untracked". The four package decisions:
(1) the 20 measurement contracts are accepted as audited; (2) the shape/tactic accumulator policy is accepted
as bounded: accumulators are stated only at the captured shape, never extrapolated; (3) the 8 lowered cells
are used for E1-E4 latency, compared only within their family (D1), always alongside the production FP16
time and the lowered-FP16/production ratio; (4) both untracked items stay out of git. Cells, evidence and
backends are unchanged: the inventory and the audit are copied, and only review fields change. Recording A5
is not a Phase B run.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.active_scope import require_active_study_gate, validate_active_inventory
from src.pipeline.precision_contract import checked_json

WORDS = "Accept all four as recommended, keep both untracked"
DECISIONS = {
    "contracts": "The 20 audited measurement contracts are accepted as is.",
    "accumulator_policy": "Accepted as bounded: the accumulator is stated only at the captured shape "
                          "(one frozen training frame after ten warmups); no extrapolation, no new capture work.",
    "lowered_latency": "Option (a): the 8 lowered cells are used for E1-E4 latency, compared only against their "
                       "matched FP16 (D1); every result also shows the production FP16 time and the "
                       "lowered-FP16/production ratio. Option 3 is not taken.",
    "housekeeping": "experiments/phase_a_setup/2026-10-03-dsvt/ and project_description.pdf stay untracked.",
}
LATENCY_REPORTING = ("Latency compared only against the matched FP16 of this lowered family; report the "
                     "production FP16 time and the lowered-FP16/production ratio alongside (A5, 2026-11-01).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    package, package_identity = checked_json(args.package)
    audit_previous, audit_identity = checked_json(package["audit"]["path"], package["audit"]["sha256"])
    inventory_previous, inventory_identity = checked_json(package["inventory"]["path"], package["inventory"]["sha256"])
    validate_active_inventory(inventory_previous)
    if (package["a5"] != "pending" or audit_previous["contract_review"] != "pending"
            or audit_previous["evidence_complete_cells"] != 20 or len(audit_previous["cells"]) != 20
            or inventory_previous["phase_a_review"] != "pending"):
        raise ValueError("Unexpected pre-review state")
    for name, digest in {**audit_previous["implementation_sha256"], **package["implementation_sha256"]}.items():
        if sha256(Path(name)) != digest:
            raise ValueError("Reviewed implementation changed since the package: " + name)
    now = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True)
    review = {"timestamp_utc": now, "kind": "a5_phase_a_review", "status": "passed", "reviewer": "Sameer",
              "user_instruction": WORDS, "decisions": DECISIONS, "package": package_identity,
              "audit": audit_identity, "inventory": inventory_identity,
              "scope_of_approval": "Phase A readiness and the 20 measurement contracts. Starting Phase B runs "
                                   "still needs Sameer's go-ahead."}
    review_path = args.output / "review.json"
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    review_identity = {"path": str(review_path), "sha256": sha256(review_path)}

    inventory = copy.deepcopy(inventory_previous)
    inventory.update(timestamp_utc=now, prior_inventory=inventory_identity, phase_a_review="passed",
                     phase_a_review_record=review_identity, phase_b_ready=True, blockers=[],
                     reviewed_measurement_contract_cells=20,
                     implementation_sha256={**inventory_previous["implementation_sha256"],
                                            "scripts/record_a5_review.py": sha256(Path("scripts/record_a5_review.py"))})
    inventory["notes"].append("A5 passed 2026-11-01 (Sameer: \"" + WORDS + "\"); cells and evidence unchanged.")
    validate_active_inventory(inventory)
    inventory_path = args.output / "inventory.json"
    inventory_path.write_text(json.dumps(inventory, indent=2) + "\n")

    contract = copy.deepcopy(audit_previous)
    for cell in contract["cells"]:
        cell["accumulator_policy"]["review"] = "passed"
        cell["accumulator_policy"]["review_record"] = review_identity
        cell["acceptance"]["accumulator"] = "passed"
        if cell["backend_kind"] == "lowered":
            cell["comparison_policy"]["latency_reporting"] = LATENCY_REPORTING
        cell.update(blockers=[], study_ready=True)
    contract.update(timestamp_utc=now, kind="a5_reviewed_measurement_contract", prior_audit=audit_identity,
                    a5_review=review_identity, inventory={"path": str(inventory_path), "sha256": sha256(inventory_path)},
                    contract_review="passed", phase_b_ready=True, study_ready_cells=20,
                    implementation_sha256={**audit_previous["implementation_sha256"],
                                           "scripts/record_a5_review.py": sha256(Path("scripts/record_a5_review.py"))},
                    interpretation="A5 passed: all 20 contracts reviewed, shape/tactic policy accepted as bounded "
                                   "(never extrapolated). No Phase B result exists yet.")
    contract_path = args.output / "contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n")
    require_active_study_gate(inventory)
    require_active_precision_contract(contract_path, inventory_path)
    print(json.dumps({"a5": "passed", "study_ready_cells": 20, "phase_b_ready": True,
                      "gates": "inventory and contract pass"}), flush=True)


if __name__ == "__main__":
    main()
