"""Move the native DSVT FP16/BF16 cells onto the explicit-projection path's evidence (W6, approved 2026-10-31).

Each native cell keeps its backend (typed PyTorch DSVTKitti) and now links: the explicit-projection stage-check
and operator-inventory record, its own per-operator instruction proof (78/78), and full-validation accuracy
re-run on that path (stamped with the fixed-order encoder too). BF16 compares against the native FP16 cell (D1).
Every other cell is carried over and the cell count must not change.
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
from src.pipeline.fixed_order_dsvt import ENCODER_MEAN
from src.pipeline.native_dsvt import ATTENTION, OPERATORS, SOURCES
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

ROOT = Path("experiments/phase_a_setup/2026-10-31-native-dsvt")
FRAMES = 3769


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = next(s for s in CONFIGURATIONS if s["id"] == "dsvt_kitti")
    previous, previous_identity = checked_json(args.inventory)
    validate_active_inventory(previous)
    inventory = copy.deepcopy(previous)
    entry = next(e for e in inventory["configs"] if e["id"] == spec["id"])
    setup_path = ROOT / "setup" / "setup.json"
    setup, _ = verify_record(setup_path)
    if setup.get("dsvt_native_attention") != ATTENTION or setup.get("dsvt_encoder_mean") != ENCODER_MEAN:
        raise ValueError("Stamped explicit-projection setup required")
    identities = {}
    for tier in ("fp16", "bf16"):
        accuracy_path = ROOT / ("accuracy-" + tier) / "accuracy.json"
        accuracy, _ = verify_record(accuracy_path)
        proof_path = ROOT / ("instructions/kitti-" + tier) / "proof.json"
        proof, _ = verify_record(proof_path)
        checks = setup["tiers"][tier]["pipeline_checks"]
        if (accuracy.get("backbone_precision") != tier or accuracy.get("pipeline") != "dsvt"
                or accuracy.get("frames") != FRAMES or accuracy.get("completed_inference_frames") != FRAMES
                or accuracy.get("checkpoint_sha256") != spec["checkpoint_sha256"]
                or accuracy.get("dsvt_native_attention") != ATTENTION or accuracy.get("dsvt_encoder_mean") != ENCODER_MEAN
                or sha256(accuracy_path.parent / "results.csv") != accuracy["results_sha256"]):
            raise ValueError("Explicit-projection native accuracy incomplete for " + tier)
        if (proof.get("precision") != tier or proof.get("native_weighted_kernel_count") != OPERATORS
                or proof.get("weighted_fallbacks") or proof.get("dsvt_native_attention") != ATTENTION
                or len(checks) < 2 or any(c["status"] != "passed" for c in checks)):
            raise ValueError("Explicit-projection native proof/stage checks incomplete for " + tier)
        if entry["precision"][tier]["status"] != "passed" or entry["precision"][tier].get("family"):
            raise ValueError("Only the registered native DSVT cells are moved")
        identities[tier] = identity(accuracy_path)
        cell = {"status": "passed", "source": identities[tier]["path"], "source_sha256": identities[tier]["sha256"],
                "backend": "pytorch", "execution": accuracy["backbone_execution"],
                "scope": "Native typed PyTorch backbones with explicit attention projections; VFE/head FP32; "
                         "fixed-order encoder mean",
                "dsvt_encoder_mean": ENCODER_MEAN, "dsvt_native_attention": ATTENTION,
                "native_weighted_operators": OPERATORS, "weighted_fallbacks": [],
                "setup": identity(setup_path), "instruction_proof": identity(proof_path),
                "accuracy": {"status": "passed", "source": identities[tier]["path"],
                             "source_sha256": identities[tier]["sha256"], "frames": FRAMES, "precision": tier},
                "superseded": entry["precision"][tier]}
        if tier == "bf16":
            cell["matched_fp16_source"] = identities["fp16"]
        entry["precision"][tier] = cell
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    if 20 - len(missing) != previous["execution_validated_cells"]:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), prior_inventory=previous_identity,
        phase_b_ready=False, phase_a_review="pending", reviewed_measurement_contract_cells=0,
        implementation_sha256={**previous["implementation_sha256"], **{
            str(p): sha256(Path(p)) for p in ("scripts/register_native_dsvt.py", *SOURCES)}})
    inventory["notes"].append("dsvt_kitti FP16/BF16 run on the explicit-projection native path (native_dsvt.py, "
                              "approved 2026-10-31) with 78/78 per-operator instruction proofs.")
    validate_active_inventory(inventory)
    args.output.mkdir(parents=True)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"moved": ["fp16", "bf16"], "execution_validated_cells": 20 - len(missing),
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
