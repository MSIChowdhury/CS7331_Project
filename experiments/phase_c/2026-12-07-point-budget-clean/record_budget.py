"""B (STATUS 2026-12-03, pre-registered): full-frame latency and detections of PP KITTI at each per-frame point budget.
GPU, bmq:sparse-int8, GPU alone. Same protocol as scripts/calibrate_controller.py (pinned core, one torch thread, TF32
off, 10 warmups, 100 repeats, wall-clock median, budget order shuffled per frame), with the NMS setting fixed at the
reference cpu@0.5. A budget b keeps a fixed random fraction b of the frame's raw points (seeded per frame, the same
subset for every tier), applied before preprocessing, so preprocessing, encoder, backbone, head and NMS all see it.
  python experiments/phase_c/2026-12-07-point-budget-clean/record_budget.py --tier fp16 --role controller_test --output DIR
Writes results.csv (frame, budget, latency), predictions.pkl (per budget) and run.json."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import random
import statistics
import subprocess
import time
import zlib
import numpy as np
import torch
from scripts.run_phase0 import measure
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.nms_control import configure

BUDGETS = (1.0, 0.75, 0.5, 0.25)
INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")
MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")


def subsample(raw, budget, frame):
    """Keep a seeded random fraction of the raw points; budget 1.0 returns the frame unchanged."""
    if budget >= 1.0:
        return raw
    points = raw["points"]
    keep = np.random.default_rng(zlib.crc32(frame.encode())).permutation(len(points))[:int(round(budget * len(points)))]
    return {**raw, "points": points[np.sort(keep)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=["fp16", "bf16", "fp8", "int8", "fp4"])
    parser.add_argument("--role", required=True, choices=["calibration", "controller_train", "controller_validation",
                                                          "controller_test"])
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--glue", choices=["pinned", "f3"], default="pinned")
    parser.add_argument("--core", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7331)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    deadline = time.monotonic() + 4 * 3600
    if "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("BMQ is committed to one RTX 5080")
    os.sched_setaffinity(0, {args.core})
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    entry = next(e for e in json.loads(INVENTORY.read_text())["configs"] if e["id"] == "pointpillars_kitti")
    frames = json.loads(MANIFEST.read_text())["roles"][args.role][:args.frames]
    args.output.mkdir(parents=True)
    record = {"kind": "phase_c_point_budget", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "backbone_precision": args.tier, "role": args.role, "frames": frames, "budgets": list(BUDGETS),
              "nms_setting": "cpu@0.5", "warmup": 10, "repeats": 100, "order_seed": args.seed, "glue": args.glue,
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": 1, "tf32": False, "status": "running"}
    save = lambda: (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    rng = random.Random(args.seed)
    rows, predictions = [], {str(b): [] for b in BUDGETS}
    with torch.inference_mode():
        harness = study_harness_from_spec(spec, args.tier, Path("data/kitti").resolve(), entry["precision"][args.tier])
        model, config = harness.model, harness.wrapper.config
        if args.glue == "f3":
            from src.pipeline import fused_lowering
            record["f3_glue"] = list(fused_lowering.configure_f3(args.tier))
        configure(model, "cpu", 0.5)
        dataset = KittiDataset(config.DATA_CONFIG, config.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
        for index, frame in enumerate(frames):
            active = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid",
                                              "--format=csv,noheader,nounits"], text=True).split()
            if len(set(active)) > 1:
                raise RuntimeError("Competing GPU compute process detected; refusing timing")
            full = harness.load_frame(frame)  # disk I/O outside timing
            order = list(BUDGETS); rng.shuffle(order)
            for budget in order:
                raw = subsample(full, budget, frame)
                cached, head_batch, _ = harness.check_frame(raw)
                if index == 0 and budget == order[0]:
                    harness.remove_diagnostics()
                meta = {"frame_id": [frame], "calib": [raw["calib"]],
                        "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))}
                pred = model.post_processing(dict(head_batch))[0]
                predictions[str(budget)].extend(dataset.generate_prediction_dicts(meta, pred, config.CLASS_NAMES))
                wall, _ = measure(harness.condition(raw, "full", "full", cached, head_batch), 10, 100, deadline)
                rows.append({"frame_id": frame, "backbone_precision": args.tier, "budget": budget,
                             "points": int(full["points"].shape[0]), "kept_points": int(raw["points"].shape[0]),
                             "detections": int(pred[0]["pred_boxes"].shape[0]),
                             "latency_median_ms": statistics.median(wall)})
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            record["completed_frames"] = index + 1
            save()
        with (args.output / "predictions.pkl").open("wb") as stream:
            pickle.dump(predictions, stream)
    record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat())
    save()


if __name__ == "__main__":
    main()
