"""Setup smoke: build registered cells through the active dispatcher on frozen training frames.

Not a measurement. Each cell runs the full forward, stage-ablation and isolated
NMS equivalence check on two calibration identities, with diagnostics removed.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.active_scope import validate_active_inventory
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.precision_contract import checked_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=["pointpillars_kitti", "pointpillars_nuscenes", "second_kitti", "dsvt_kitti"])
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory, inventory_identity = checked_json(args.inventory)
    validate_active_inventory(inventory)
    kitti_manifest = json.loads(Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json").read_text())
    rows = []
    with torch.inference_mode():
        for spec in (s for s in CONFIGURATIONS if s["id"] in args.configs):
            entry = next(e for e in inventory["configs"] if e["id"] == spec["id"])
            frames = (inventory["nuscenes"]["calibration_ids"] if spec["dataset"] == "nuscenes"
                      else kitti_manifest["roles"]["calibration"])[:2]
            # Each cell, then each matched FP16 baseline (decision D1) the Phase B planner schedules.
            jobs = [(tier, evidence, None) for tier, evidence in entry["precision"].items()]
            jobs += [("fp16", baseline_evidence(b), b["for"]) for b in matched_baselines(entry)]
            for tier, evidence, matched_for in jobs:
                if evidence["status"] != "passed":
                    continue
                harness = study_harness_from_spec(spec, tier, args.root.resolve(), evidence)
                harness.remove_diagnostics()
                for frame in frames:
                    # nuScenes study loaders index validation only; calibration tokens use the training reader.
                    raw = (harness.wrapper.load_calibration_frame(frame) if spec["dataset"] == "nuscenes"
                           else harness.load_frame(frame))
                    _, _, detections = harness.check_frame(raw)
                    rows.append({"configuration": spec["id"], "precision": tier, "matched_baseline_for": matched_for, "frame": frame,
                                 "backend": harness.backend, "status": "passed", "detections": detections,
                                 "registered_family_sha256": harness.wrapper.report.get("registered_family_sha256"),
                                 "actual_openpcdet_forward_equivalent": True, "all_stage_ablations_equivalent": True,
                                 "isolated_nms_equivalent": True, "diagnostic_hooks_removed": True})
                    print(json.dumps(rows[-1]), flush=True)
                del harness
                torch.cuda.empty_cache()
    args.output.mkdir(parents=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "kind": "active_dispatch_setup_smoke", "inventory": inventory_identity,
              "checks": rows, "cells": len({(r["configuration"], r["precision"]) for r in rows if not r["matched_baseline_for"]}),
              "matched_baselines": len({(r["configuration"], tuple(r["matched_baseline_for"])) for r in rows if r["matched_baseline_for"]}),
              "study_results": False, "phase_b_ready": False, "latency": "not benchmarked",
              "implementation_sha256": {str(p): sha256(p) for p in (
                  Path("scripts/check_active_dispatch.py"), Path("src/pipeline/active_backends.py"),
                  Path("src/pipeline/lowered_backends.py"), Path("src/pipeline/lowered_kitti_backends.py"),
                  Path("src/pipeline/order_free_harness.py"), Path("src/pipeline/fixed_order_dsvt.py"),
                  Path("src/pipeline/fast_lowering.py"), Path("src/pipeline/native_dsvt.py"),
                  Path("src/pipeline/active_dispatch.py"),
                  Path("src/pipeline/stage_harness.py"))}}
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
