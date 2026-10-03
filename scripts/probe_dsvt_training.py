"""Bounded real-data DSVT training probe; never launches full training."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import statistics
import subprocess
import sys
import time
import traceback
import zipfile

CANDIDATE = Path("experiments/phase_a_setup/2026-10-03-dsvt-reviewed")
PLANE_SOURCE = "https://drive.google.com/file/d/1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp/view"
KINDS = {"velodyne": "bin", "calib": "txt", "image_2": "png", "label_2": "txt"}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def training_estimate(samples_ms, frames=3712, effective_batch=4, epochs=80):
    if not samples_ms or any(not math.isfinite(x) or x <= 0 for x in samples_ms):
        raise ValueError("Training estimate requires positive finite measured step times")
    if min(frames, effective_batch, epochs) <= 0:
        raise ValueError("Positive training dimensions required")
    steps = math.ceil(frames / effective_batch) * epochs
    mean = statistics.mean(samples_ms)
    return {"frames": frames, "effective_batch": effective_batch, "epochs": epochs,
            "optimizer_steps": steps, "mean_step_ms": mean,
            "training_loop_hours": steps * mean / 3_600_000,
            "caveat": "Probe subset with its augmentation database; full-data distribution, validation, "
                      "checkpoint writes, downloads, preparation and reruns are not measured. "
                      "This extrapolation is not a guaranteed upper bound."}

def verify_training_subset(manifest, official_train, root):
    frames = manifest["calibration_ids"]
    if not frames or len(frames) != len(set(frames)) or not set(frames) <= set(official_train):
        raise ValueError("Probe must use unique official training frames")
    if set(frames) & set(manifest["evaluation_ids"]):
        raise ValueError("Probe cannot train on pilot evaluation frames")
    records = {item["path"]: item for item in manifest["files"]}
    verified = []
    for frame in frames:
        for kind, ext in KINDS.items():
            relative = f"training/{kind}/{frame}.{ext}"
            expected = records.get(relative)
            path = root / relative
            if expected is None or not path.is_file() or sha(path) != expected["sha256"]:
                raise ValueError("Unverified probe input: " + relative)
            verified.append(expected)
    return frames, verified

def prepare(output, root, probe):
    import numpy as np
    import yaml
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    audit = json.loads((CANDIDATE / "source_audit.json").read_text())
    for item in audit["candidate_files"]:
        if sha(CANDIDATE / item["path"]) != item["sha256"]:
            raise ValueError("Pinned candidate config changed")
    train_path = Path("/opt/OpenPCDet/data/kitti/ImageSets/train.txt")
    train = train_path.read_text().split()
    manifest = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    frames, files = verify_training_subset(manifest, train, root)
    probe.mkdir(parents=True, exist_ok=False)
    for item in files:
        dest = probe / item["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(root / item["path"])
    planes = Path("data/dsvt_feasibility/downloads/road_planes.zip").resolve()
    if not planes.is_file():
        planes.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "gdown",
            "https://drive.google.com/uc?id=1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp",
            "-O", str(planes)], check=True, timeout=90)
    plane_records = []
    with zipfile.ZipFile(planes) as archive:
        for frame in frames:
            data = archive.read("planes/" + frame + ".txt")
            coefficients = np.array([float(x) for x in data.decode().splitlines()[3].split()])
            if coefficients.shape != (4,) or not np.isfinite(coefficients).all() or np.linalg.norm(coefficients[:3]) == 0:
                raise ValueError("Invalid road plane: " + frame)
            path = probe / "training/planes" / (frame + ".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            plane_records.append({"frame": frame, "sha256": hashlib.sha256(data).hexdigest()})
    (probe / "ImageSets").mkdir()
    (probe / "ImageSets/probe_train.txt").write_text("\n".join(frames) + "\n")
    previous = Path.cwd()
    try:
        os.chdir(CANDIDATE.resolve())
        cfg = cfg_from_yaml_file("cfgs/kitti_models/second_with_DSVT_pillar.yaml", EasyDict())
    finally:
        os.chdir(previous)
    cfg.DATA_CONFIG.pop("_BASE_CONFIG_", None)
    cfg.DATA_CONFIG.DATA_PATH = str(probe)
    cfg.DATA_CONFIG.DATA_SPLIT = EasyDict(train="probe_train", test="probe_train")
    cfg.DATA_CONFIG.INFO_PATH = EasyDict(train=["kitti_infos_probe.pkl"], test=[])
    for augmentation in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST:
        if augmentation.NAME == "gt_sampling":
            augmentation.DB_INFO_PATH = ["kitti_dbinfos_probe_train.pkl"]
    (output / "probe_config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(cfg)), sort_keys=False))
    dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=probe)
    with (output / "preparation.log").open("w") as log, contextlib.redirect_stdout(log):
        infos = dataset.get_infos(num_workers=2, count_inside_pts=False, sample_id_list=frames)
        with (probe / "kitti_infos_probe.pkl").open("wb") as stream:
            pickle.dump(infos, stream)
        dataset.create_groundtruth_database(probe / "kitti_infos_probe.pkl", cfg.CLASS_NAMES, split="probe_train")
    with (probe / "kitti_dbinfos_probe_train.pkl").open("rb") as stream:
        db = pickle.load(stream)
    missing = {kind: sum(not (root / f"training/{kind}/{frame}.{ext}").is_file()
                         for frame in train) for kind, ext in KINDS.items()}
    report = {"frames": frames, "source_manifest": "experiments/phase_0_pilot/data_manifest.json",
              "verified_files": files, "official_train_split_sha256": sha(train_path),
              "subset_training_only": True, "probe_root": str(probe),
              "augmentation": "Pinned recipe including GT sampling and road planes; subset-only GT database",
              "road_planes_source": PLANE_SOURCE, "road_planes_archive_sha256": sha(planes),
              "road_planes": plane_records, "gt_database_objects": {k: len(v) for k, v in db.items()},
              "infos_sha256": sha(probe / "kitti_infos_probe.pkl"),
              "dbinfos_sha256": sha(probe / "kitti_dbinfos_probe_train.pkl"),
              "probe_config_sha256": sha(output / "probe_config.yaml"),
              "full_training_missing_files_by_kind": missing,
              "full_training_inputs_present": not any(missing.values()),
              "full_training_recipe_ready": False}
    (output / "data_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    return cfg

def worker(args):
    import numpy as np
    import torch
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    sys.path.insert(0, "/opt/OpenPCDet/tools")
    from train_utils.optimization import build_optimizer, build_scheduler
    from src.pipeline.pilot_results import percentile, ResultRow
    directory = args.output / ("batch_" + str(args.batch_size))
    directory.mkdir()
    report = {"pipeline": "dsvt", "dataset": "kitti", "kind": "training_feasibility",
              "status": "blocked", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "microbatch": args.batch_size, "effective_batch": 4,
              "accumulation": 4 // args.batch_size, "warmup": args.warmup, "measure": args.measure,
              "precision": "FP32, TF32 disabled", "checkpoint": "none; probe weights discarded",
              "accuracy": "not evaluated", "phase_b_ready": False}
    samples = []
    try:
        torch.set_num_threads(1)
        random.seed(7331); np.random.seed(7331); torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cfg = cfg_from_yaml_file(str(args.output / "probe_config.yaml"), EasyDict())
        dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=True,
                               root_path=Path(cfg.DATA_CONFIG.DATA_PATH),
                               logger=common_utils.create_logger())
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                  num_workers=2, pin_memory=True, drop_last=True,
                  collate_fn=dataset.collate_batch, persistent_workers=True,
                  generator=torch.Generator().manual_seed(7331))
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
        optimizer = build_optimizer(model, cfg.OPTIMIZATION)
        scheduler, _ = build_scheduler(optimizer, 928, 80, -1, cfg.OPTIMIZATION)
        iterator = iter(loader)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        anchor_parameter = next(model.backbone_3d.parameters())
        initial_parameter = anchor_parameter.detach().clone()
        deadline = time.monotonic() + args.max_seconds
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first_gradient_coverage = None
        with (directory / "samples.csv").open("w", newline="") as stream:
            fields = ("step", "warmup", "wall_ms", "cuda_ms", "loss", "gradient_norm",
                      "frames", "points", "max_allocated_gib", "max_reserved_gib")
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for step in range(args.warmup + args.measure):
                if time.monotonic() > deadline:
                    raise TimeoutError("Bounded training-probe deadline reached")
                start = time.perf_counter()
                begin.record()
                scheduler.step(step)
                optimizer.zero_grad()
                losses, frame_ids, point_count = [], [], 0
                for micro in range(report["accumulation"]):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        iterator = iter(loader); batch = next(iterator)
                    frame_ids.extend(batch["frame_id"].tolist())
                    point_count += len(batch["points"])
                    load_data_to_gpu(batch)
                    returned, _, _ = model(batch)
                    loss = returned["loss"].mean()
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("Nonfinite training loss")
                    losses.append(float(loss.detach()))
                    (loss / report["accumulation"]).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP,
                                                     error_if_nonfinite=True)
                if first_gradient_coverage is None:
                    first_gradient_coverage = {name: sum(p.grad is not None for p in module.parameters())
                                               for name, module in (("vfe", model.vfe),
                                               ("dsvt", model.backbone_3d), ("head", model.dense_head))}
                    if not all(first_gradient_coverage.values()):
                        raise RuntimeError("A required detector component has no gradients")
                optimizer.step()
                end.record(); end.synchronize()
                row = {"step": step, "warmup": step < args.warmup,
                       "wall_ms": (time.perf_counter() - start) * 1000,
                       "cuda_ms": begin.elapsed_time(end), "loss": statistics.mean(losses),
                       "gradient_norm": float(norm), "frames": "|".join(frame_ids),
                       "points": point_count, "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                       "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
                writer.writerow(row); stream.flush()
                samples.append(row)
                if step == 0 or (step + 1) % 10 == 0:
                    print(json.dumps({"batch": args.batch_size, **{k: row[k] for k in
                                      ("step", "loss", "wall_ms", "max_allocated_gib")}}), flush=True)
        measured = [row for row in samples if not row["warmup"]]
        if len(measured) != args.measure:
            raise RuntimeError("Incomplete measurements")
        parameter_change = float((anchor_parameter.detach() - initial_parameter).norm())
        if parameter_change <= 0 or not bool(torch.isfinite(anchor_parameter).all()):
            raise FloatingPointError("DSVT parameter update invalid")
        times = [row["wall_ms"] for row in measured]
        cuda = [row["cuda_ms"] for row in measured]
        report.update(status="passed", completed_optimizer_steps=len(samples),
            finite_loss_and_gradient_steps=len(samples), gradient_coverage=first_gradient_coverage,
            dsvt_parameter_change_l2=parameter_change,
            median_step_ms=statistics.median(times), p95_step_ms=percentile(times, .95),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            gpu=torch.cuda.get_device_name(), gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
            torch=torch.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
            loss_first=samples[0]["loss"], loss_last=samples[-1]["loss"],
            estimate=training_estimate(times),
            limitations=["50 training scenes and subset augmentation database; no convergence/accuracy claim",
                         "Two loading workers, serial gradient accumulation if needed; BN differs across microbatches",
                         "Clocks unlocked; CUDA elapsed includes stream idle gaps; wall time includes loading",
                         "Only initial optimizer schedule steps tested; full-data/runtime distribution may differ"])
        result = ResultRow(frame_id="training_probe_50_frames", backbone_precision="fp32",
            stage="training_optimizer_step", measurement="data_forward_backward_optimizer",
            latency_median_ms=report["median_step_ms"], latency_p95_ms=report["p95_step_ms"],
            cuda_median_ms=statistics.median(cuda), repeats=args.measure, warmup=args.warmup,
            experiment="phase_a_dsvt_training_feasibility", pipeline="dsvt", dataset="kitti", backend="pytorch")
        with (directory / "results.csv").open("w", newline="") as stream:
            row = result.to_dict(); writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader(); writer.writerow(row)
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["completed_optimizer_steps"] = len(samples)
        report["traceback"] = traceback.format_exc()
        if torch.cuda.is_available():
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            report["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        print(json.dumps(report["error"]), flush=True)
    (directory / "feasibility.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "passed" else 2

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--max-seconds", type=int, default=1200)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        return worker(args)
    if (args.warmup, args.measure) != (10, 100) or not 60 <= args.max_seconds <= 1800:
        parser.error("Use 10 warmups, 100 measurements, and a 1–30 minute time budget")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "training_feasibility_summary", "pipeline": "dsvt", "dataset": "kitti",
              "status": "blocked", "phase_b_ready": False, "full_training_started": False,
              "max_seconds": args.max_seconds, "attempts": []}
    started = time.monotonic()
    try:
        probe = Path("data/dsvt_feasibility") / args.output.name
        prepare(args.output, args.root.resolve(), probe.resolve())
        for batch in (4, 2, 1):
            remaining = int(args.max_seconds - (time.monotonic() - started))
            if remaining < 60:
                raise TimeoutError("Insufficient remaining probe budget")
            command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       "--output", str(args.output), "--batch-size", str(batch),
                       "--max-seconds", str(remaining)]
            with (args.output / f"batch_{batch}.log").open("w") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=remaining)
            attempt_path = args.output / f"batch_{batch}/feasibility.json"
            if not attempt_path.is_file():
                raise RuntimeError("Worker failed without evidence; inspect its log")
            attempt = json.loads(attempt_path.read_text())
            report["attempts"].append({"microbatch": batch, "status": attempt["status"],
                                      "evidence": str(attempt_path.relative_to(args.output)),
                                      "error": attempt.get("error")})
            if attempt["status"] == "passed":
                report.update(status="passed", selected_microbatch=batch, estimate=attempt["estimate"],
                              peak_allocated_gib=attempt["peak_allocated_gib"],
                              peak_reserved_gib=attempt["peak_reserved_gib"],
                              median_step_ms=attempt["median_step_ms"], p95_step_ms=attempt["p95_step_ms"])
                break
            if attempt.get("error", {}).get("type") not in ("OutOfMemoryError", "CudaOutOfMemoryError"):
                break
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["traceback"] = traceback.format_exc()
    report["elapsed_seconds"] = time.monotonic() - started
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 2

if __name__ == "__main__":
    raise SystemExit(main())
