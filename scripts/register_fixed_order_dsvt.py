"""Move the native DSVT FP16/BF16 cells onto fixed-order-encoder evidence (approved 2026-10-31).

The lowered DSVT family (FP8/INT8/FP4 and its matched FP16) is registered by register_lowered_kitti.py
on a stamped setup. The two native cells keep their backend (typed PyTorch, DSVTKitti) but their
evidence is replaced by full-validation accuracy re-run on the fixed-order encoder. Every other cell
is carried over unchanged and the validated-cell count must not change.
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
from src.pipeline.fixed_order_dsvt import ENCODER_MEAN, evidence_is_fixed
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

NATIVE = ("fp16", "bf16")
FRAMES = 3769


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    for tier in NATIVE:
        parser.add_argument("--" + tier + "-accuracy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = next(s for s in CONFIGURATIONS if s["id"] == "dsvt_kitti")
    previous, previous_identity = checked_json(args.inventory)
    validate_active_inventory(previous)
    inventory = copy.deepcopy(previous)
    entry = next(e for e in inventory["configs"] if e["id"] == spec["id"])
    for tier in NATIVE:
        path = getattr(args, tier + "_accuracy")
        accuracy, _ = verify_record(path)
        if (accuracy.get("status") != "passed" or accuracy.get("kind") != "phase_a_baseline_accuracy"
                or accuracy.get("pipeline") != "dsvt" or accuracy.get("backbone_precision") != tier
                or accuracy.get("frames") != FRAMES or accuracy.get("completed_inference_frames") != FRAMES
                or accuracy.get("checkpoint_sha256") != spec["checkpoint_sha256"]
                or accuracy.get("dsvt_encoder_mean") != ENCODER_MEAN
                or sha256(path.parent / "results.csv") != accuracy["results_sha256"]):
            raise ValueError("Fixed-order native DSVT accuracy incomplete for " + tier)
        if entry["precision"][tier]["status"] != "passed":
            raise ValueError("Only already-registered native cells are moved")
        ident = identity(path)
        entry["precision"][tier] = {
            "status": "passed", "source": ident["path"], "source_sha256": ident["sha256"], "backend": "pytorch",
            "scope": "Native typed PyTorch 3D/dense 2D backbones; VFE/head FP32; fixed-order encoder mean",
            "execution": accuracy["backbone_execution"], "dsvt_encoder_mean": ENCODER_MEAN,
            "accuracy": {"status": "passed", "source": ident["path"], "source_sha256": ident["sha256"],
                         "frames": FRAMES, "precision": tier},
            "superseded": previous["configs"][[e["id"] for e in previous["configs"]].index(spec["id"])]["precision"][tier]}
    for tier in ACTIVE_PRECISIONS:
        if not evidence_is_fixed(entry["precision"][tier]):
            raise ValueError("DSVT " + tier + " evidence is not on the fixed-order encoder")
    missing = [{"configuration": e["id"], "precision": t} for e in inventory["configs"]
               for t in ACTIVE_PRECISIONS if e["precision"][t]["status"] != "passed"]
    if 20 - len(missing) != previous["execution_validated_cells"]:
        raise ValueError("Unexpected support change requires a new inventory review")
    inventory.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), prior_inventory=previous_identity,
        phase_b_ready=False, phase_a_review="pending", reviewed_measurement_contract_cells=0,
        implementation_sha256={**previous["implementation_sha256"], **{str(p): sha256(p) for p in (
            Path(__file__), Path("src/pipeline/fixed_order_dsvt.py"), Path("scripts/run_fixed_order_dsvt.py"))}})
    inventory["notes"].append("dsvt_kitti: every tier runs on the fixed-order encoder mean (approved 2026-10-31); "
                              "native FP16/BF16 evidence re-run on it; the dispatcher refuses unstamped DSVT evidence.")
    validate_active_inventory(inventory)
    args.output.mkdir(parents=True)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"moved": list(NATIVE), "execution_validated_cells": 20 - len(missing),
                      "phase_b_ready": False}), flush=True)


if __name__ == "__main__":
    main()
