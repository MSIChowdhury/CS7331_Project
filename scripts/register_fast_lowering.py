"""Re-register every lowered family on the operand-first glue (W6, approved 2026-10-31).

Each registered lowered family keeps its frozen setup (weights, calibration, reference checks) and is
re-issued with the reviewed glue-equivalence record, new stamped instruction proofs and new stamped
full-validation accuracy. Cells that pointed at the W2-glue family point at the new one; the old
family is kept as `superseded_family`. Every other cell is carried over and the cell count must not change.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts.register_pointpillars_families import identity
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.fast_lowering import GLUE, SOURCES
from src.pipeline.lowered_backends import FACTORY, verified_lowered_family
from src.pipeline.lowered_kitti_backends import verified_lowered_kitti_family
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

NEW = Path("experiments/phase_a_setup/2026-10-31-fast-lowering")
NAMES = {"pointpillars_kitti": "pp-kitti", "pointpillars_nuscenes": "pp-nuscenes", "second_kitti": "second",
         "dsvt_kitti": "dsvt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    previous, previous_identity = checked_json(args.inventory)
    validate_active_inventory(previous)
    review, _ = verify_record(args.review)
    if review.get("kind") != "fast_lowering_family_review" or review.get("lowering_glue") != GLUE:
        raise ValueError("Operand-first glue review required")
    inventory = copy.deepcopy(previous)
    specs = {s["id"]: s for s in CONFIGURATIONS}
    args.output.mkdir(parents=True)
    moved = []
    for entry in inventory["configs"]:
        spec = specs[entry["id"]]
        cells = [t for t in ACTIVE_PRECISIONS if entry["precision"][t].get("family")
                 and verify_record(entry["precision"][t]["family"]["path"])[0].get("factory") == FACTORY]
        if not cells:
            continue
        old_identity = entry["precision"][cells[0]]["family"]
        if any(entry["precision"][t]["family"] != old_identity for t in cells):
            raise ValueError("One lowered family per configuration expected")
        old, _ = verify_record(old_identity["path"], old_identity["sha256"])
        reviewed = review["configurations"][spec["id"]]
        if reviewed["setup"] != old["evidence"]["setup"]:
            raise ValueError("Review covers a different setup than the registered family")
        name, dataset = NAMES[spec["id"]], spec["dataset"]
        family = copy.deepcopy(old)
        family["evidence"] = {"setup": old["evidence"]["setup"], "review": identity(args.review),
                              "accuracy": reviewed["accuracy"], "glue": reviewed["glue"]}
        for tier in family["precisions"]:
            family["evidence"]["proof_" + tier] = identity(NEW / (name + "-instructions") / (dataset + "-" + tier) / "proof.json")
        family.update(timestamp_utc=datetime.now(timezone.utc).isoformat(), lowering_glue=GLUE,
                      superseded_family=old_identity, measurement_contract_review="pending", phase_b_ready=False)
        family["implementation_sha256"] = {**old["implementation_sha256"], **{
            str(p): sha256(Path(p)) for p in (Path(__file__).relative_to(Path.cwd()), *SOURCES)}}
        folder = args.output / (spec["id"] + "-lowered_family")
        folder.mkdir()
        path = folder / "family.json"
        path.write_text(json.dumps(family, indent=2) + "\n")
        verify = verified_lowered_family if spec["pipeline"] == "pointpillars" else verified_lowered_kitti_family
        for tier in family["precisions"]:
            verify(path, sha256(path), spec, tier)
        new_identity = identity(path)
        for tier in cells:
            cell = entry["precision"][tier]
            cell.update(source=new_identity["path"], source_sha256=new_identity["sha256"], family=new_identity,
                        lowering_glue=GLUE, superseded_family=old_identity)
            cell["accuracy"] = {**cell["accuracy"], "source": reviewed["accuracy"]["path"],
                                "source_sha256": reviewed["accuracy"]["sha256"]}
            cell["matched_fp16"] = {"family": new_identity, "precision": "fp16"}
            moved.append({"configuration": spec["id"], "precision": tier})
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    if 20 - len(missing) != previous["execution_validated_cells"] or len(moved) != 8:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), prior_inventory=previous_identity,
        phase_b_ready=False, phase_a_review="pending", reviewed_measurement_contract_cells=0,
        implementation_sha256={**previous["implementation_sha256"], **{
            str(p): sha256(Path(p)) for p in (Path(__file__).relative_to(Path.cwd()), *SOURCES)}})
    inventory["notes"].append("All 8 lowered cells run on the operand-first glue (fast_lowering.py, approved "
                              "2026-10-31), bitwise identical to the W2 glue on frozen training frames; the "
                              "dispatcher refuses lowered families without that evidence.")
    validate_active_inventory(inventory)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"moved": len(moved), "execution_validated_cells": 20 - len(missing),
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
