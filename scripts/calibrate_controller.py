"""Phase C calibration profiling: latency and native accuracy of each (NMS placement, score threshold) setting.

For one configuration and backbone tier, on the frozen KITTI calibration role (training split, never held-out data):
full-frame and isolated post-processing latency per setting (cudaEvent + wall, 10 warmups, 100 repeats, median+p95,
setting order shuffled per frame), native KITTI AP_R40 per setting over the same frames (the frozen quality lookup
source), and the measured cost of switching settings. Pinned to one core, one torch thread, TF32 off, as Phase B.
Switching only rewrites two config fields, so its cost is timed directly instead of profiling 30 transitions.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import numpy as np
import torch
from scripts.run_phase0 import measure
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.nms_control import configure
from src.pipeline.pilot_results import percentile

SETTINGS = [(p, t) for p in ("cpu", "gpu") for t in (0.3, 0.5, 0.7)] + [("gpu", 0.1)]  # last: OpenPCDet default


def label(setting):
    return f"{setting[0]}@{setting[1]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pointpillars_kitti",
                        choices=["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"])
    parser.add_argument("--tier", required=True, choices=["fp16", "bf16", "fp8", "int8", "fp4"])
    parser.add_argument("--inventory", type=Path, default=Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--role", default="calibration",
                        choices=["calibration", "controller_train", "controller_validation", "controller_test"])
    parser.add_argument("--frames", type=int, default=None, help="first N frames of the role (default: all)")
    parser.add_argument("--no-default", action="store_true", help="skip the OpenPCDet default gpu@0.1 (not an action)")
    parser.add_argument("--core", type=int, default=2)
    parser.add_argument("--cotenant", default=None, help="C2 only: name of the deliberate GPU co-tenant; disables the refusal")
    parser.add_argument("--glue", choices=["pinned", "f3"], default="pinned",
                        help="f3: fused glue for the lowered FP4/FP16 GEMMs (src/pipeline/fused_lowering.F3_GLUE)")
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
    spec = next(s for s in CONFIGURATIONS if s["id"] == args.config)
    entry = next(e for e in json.loads(args.inventory.read_text())["configs"] if e["id"] == args.config)
    nuscenes = spec["dataset"] == "nuscenes"
    manifest = Path(entry["precision"][args.tier]["data_manifest"]) if nuscenes else args.manifest
    frames = json.loads(manifest.read_text())["roles"][args.role][:args.frames]
    settings = SETTINGS[:-1] if args.no_default else SETTINGS
    args.output.mkdir(parents=True)
    record = {"kind": "phase_c_calibration", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "configuration": args.config, "backbone_precision": args.tier, "role": args.role,
              "frames": frames, "settings": [label(s) for s in settings], "warmup": 10, "repeats": 100,
              "order_seed": args.seed, "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": 1, "tf32": False,
              "gpu": torch.cuda.get_device_name(), "cotenant": args.cotenant, "glue": args.glue, "status": "running"}
    save = lambda: (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    rng = random.Random(args.seed)
    rows, predictions = [], {label(s): [] for s in settings}
    with torch.inference_mode():
        harness = study_harness_from_spec(spec, args.tier, Path("data/kitti").resolve(), entry["precision"][args.tier])
        model, config = harness.model, harness.wrapper.config
        record["backend"] = harness.backend
        if args.glue == "f3":  # detections are bitwise identical to the pinned glue (fused_e2e check); latency changes
            from src.pipeline import fused_lowering
            record["f3_glue"] = list(fused_lowering.configure_f3(args.tier))
        tick = time.perf_counter()
        for i in range(1000):
            configure(model, *SETTINGS[i % len(SETTINGS)])
        record["switch_cost_ms"] = (time.perf_counter() - tick) * 1000 / 1000
        dataset = harness.wrapper.dataset if nuscenes else KittiDataset(
            config.DATA_CONFIG, config.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
        load = harness.load_frame  # nuScenes calibration/controller_train tokens are training-split
        if nuscenes and args.role in ("calibration", "controller_train"):
            load = getattr(harness.wrapper, "load_calibration_frame" if args.role == "calibration" else "load_training_frame")
        for index, frame in enumerate(frames):
            active = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid",
                                              "--format=csv,noheader,nounits"], text=True).split()
            if len(set(active)) > 1 and not args.cotenant:
                raise RuntimeError("Competing GPU compute process detected; refusing timing")
            raw = load(frame)  # disk I/O outside timing
            cached, head_batch, _ = harness.check_frame(raw)
            if index == 0:
                harness.remove_diagnostics()
            meta = {"frame_id": [frame], "metadata": [{"token": frame}]} if nuscenes else {
                "frame_id": [frame], "calib": [raw["calib"]], "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))}
            order = list(settings); rng.shuffle(order)
            for setting in order:
                configure(model, *setting)
                pred = model.post_processing(dict(head_batch))[0]
                predictions[label(setting)].extend(dataset.generate_prediction_dicts(meta, pred, config.CLASS_NAMES))
                for kind, function in (("full", harness.condition(raw, "full", "full", cached, head_batch)),
                                       ("postprocess", lambda: model.post_processing(dict(head_batch))[0])):
                    wall, cuda = measure(function, 10, 100, deadline)
                    rows.append({"frame_id": frame, "backbone_precision": args.tier, "setting": label(setting),
                                 "nms_placement": setting[0], "score_threshold": setting[1], "measurement": kind,
                                 "detections": int(pred[0]["pred_boxes"].shape[0]), "points": int(raw["points"].shape[0]),
                                 "latency_median_ms": statistics.median(wall), "latency_p95_ms": percentile(wall, .95),
                                 "cuda_median_ms": statistics.median(cuda), "cuda_p95_ms": percentile(cuda, .95)})
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            record["completed_frames"] = index + 1
            save()
        configure(model, "gpu", 0.1)
        import pickle  # per-setting predictions, so a policy's held-out accuracy can be scored later
        with (args.output / "predictions.pkl").open("wb") as stream:
            pickle.dump(predictions, stream)
        if args.role != "calibration":  # labels of controller roles are never read here
            record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat())
            save()
            return
        if nuscenes:  # nuScenes calibration accuracy: scripts/score_calibration_nuscenes.py on predictions.pkl
            record.update(status="passed", accuracy_pending="nuscenes", finished_utc=datetime.now(timezone.utc).isoformat())
            save()
            return
        dataset.kitti_infos = dataset.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=frames)
        record["accuracy"] = {}
        for name, preds in predictions.items():
            _, metrics = dataset.evaluation(preds, config.CLASS_NAMES)
            per_class = {c: float(metrics[f"{c}_3d/moderate_R40"]) for c in config.CLASS_NAMES}
            record["accuracy"][name] = {"ap_r40_3d_moderate": per_class, "map_moderate": statistics.mean(per_class.values())}
    record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat())
    save()
    print(json.dumps({k: record["accuracy"][k]["map_moderate"] for k in record["accuracy"]}))


if __name__ == "__main__":
    main()
