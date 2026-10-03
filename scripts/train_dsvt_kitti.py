"""Train the approved pinned DSVT/KITTI model with epoch-boundary resume."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import signal
import statistics
import sys
import time
import uuid

from scripts.prepare_dsvt_training import atomic_json, official_splits, sha, KINDS

def verify_dataset(manifest, config_path):
    root = Path(manifest["root"])
    if manifest.get("status") != "ready" or not manifest.get("training_validation_disjoint"):
        raise ValueError("Full training dataset is not verified and ready")
    official = official_splits(Path("/opt/OpenPCDet/data/kitti/ImageSets"))
    if manifest["train_frames"] != official["train"]:
        raise ValueError("Training split differs from pinned official split")
    if sha(config_path) != manifest["recipe"]["config_sha256"]:
        raise ValueError("Training configuration changed after preparation")
    expected_paths = {f"training/{kind}/{frame}.{ext}" for frame in official["train"]
                      for kind, ext in KINDS.items()}
    records = manifest["files"]
    if len(records) != len(expected_paths) or {r["path"] for r in records} != expected_paths:
        raise ValueError("Training manifest contains missing, duplicate or extra files")
    for record in records:
        path = root / record["path"]
        if not path.is_file() or sha(path) != record["sha256"]:
            raise ValueError("Training input changed: " + record["path"])
    for filename, key in (("kitti_infos_train.pkl", "infos_sha256"),
                          ("kitti_dbinfos_train.pkl", "dbinfos_sha256")):
        if sha(root / filename) != manifest["recipe"][key]:
            raise ValueError("Prepared metadata changed: " + filename)
    planes = manifest["recipe"]["road_planes"]
    if len(planes) != len(official["train"]) or {r["frame"] for r in planes} != set(official["train"]):
        raise ValueError("Road planes do not match the complete training split")
    for record in planes:
        if sha(root / "training/planes" / (record["frame"] + ".txt")) != record["sha256"]:
            raise ValueError("Road plane changed")
    if any(manifest["recipe"]["groundtruth_objects"].get(name, 0) <= 0
           for name in ("Car", "Pedestrian", "Cyclist")):
        raise ValueError("A training class has no augmentation objects")
    return root, official["train"]

def validate_resume(checkpoint, identity, steps_per_epoch, epochs):
    if checkpoint.get("training_identity") != identity:
        raise ValueError("Checkpoint recipe/data identity differs")
    epoch, step = checkpoint["epoch"], checkpoint["it"]
    if not isinstance(epoch, int) or not 0 <= epoch <= epochs or step != epoch * steps_per_epoch:
        raise ValueError("Checkpoint is not a completed epoch boundary")
    return epoch, step

def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def save_checkpoint(path, model, optimizer, epoch, step, identity, history):
    import torch
    state = {"epoch": epoch, "it": step,
             "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
             "optimizer_state": optimizer.state_dict(),
             "training_identity": identity, "history": history,
             "version": "pcdet+233f849_bmq_dsvt",
             "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    temporary = path.with_name(path.name + ".partial")
    torch.save(state, temporary)
    # Keep one prior completed epoch, then atomically replace latest.
    previous = path.with_name("previous.pth")
    if path.is_file():
        path.replace(previous)
    temporary.replace(path)

def run(args):
    import fcntl
    import numpy as np
    import torch
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from src.pipeline.pilot_results import percentile, ResultRow
    sys.path.insert(0, "/opt/OpenPCDet/tools")
    from train_utils.optimization import build_optimizer, build_scheduler
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    lock = (args.checkpoints / "training.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = args.output / "progress.json"
    status = {"status": "verifying", "pipeline": "dsvt", "dataset": "kitti",
              "requested_epochs": args.epochs, "completed_epochs": 0, "optimizer_steps": 0,
              "microbatch": 2, "accumulation": 2, "effective_batch": 4,
              "precision": "FP32, TF32 disabled", "seed": 7331,
              "accuracy": "not evaluated", "phase_b_ready": False,
              "checkpoint_directory": str(args.checkpoints),
              "started_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(status_path, status)
    stop = [False]
    def stop_handler(signum, frame):
        stop[0] = True
        print("Stop requested: will finish current epoch and save checkpoint.", flush=True)
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    try:
        manifest = json.loads(args.manifest.read_text())
        root, frames = verify_dataset(manifest, args.config)
        cfg = cfg_from_yaml_file(str(args.config), EasyDict())
        if cfg.MODEL.BACKBONE_3D.NAME != "DSVT" or cfg.OPTIMIZATION.NUM_EPOCHS != args.epochs:
            raise ValueError("Run differs from approved DSVT 80-epoch recipe")
        if cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU != 2 or len(frames) % 4:
            raise ValueError("Expected microbatch 2 and exact effective batches of 4")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(7331); np.random.seed(7331); torch.manual_seed(7331)
        dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=True,
                               root_path=root, logger=common_utils.create_logger())
        if len(dataset) != len(frames):
            raise ValueError("Prepared dataset length differs from official train split")
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
        optimizer = build_optimizer(model, cfg.OPTIMIZATION)
        steps_per_epoch = len(frames) // 4
        total_steps = steps_per_epoch * args.epochs
        scheduler, _ = build_scheduler(optimizer, steps_per_epoch, args.epochs, -1, cfg.OPTIMIZATION)
        identity = {"data_manifest_sha256": sha(args.manifest),
                    "config_sha256": sha(args.config), "trainer_sha256": sha(Path(__file__)),
                    "seed": 7331, "microbatch": 2, "accumulation": 2,
                    "epochs": args.epochs, "steps_per_epoch": steps_per_epoch,
                    "openpcdet_commit": manifest["openpcdet_commit"]}
        latest = args.checkpoints / "latest.pth"
        epoch_start, global_step, history = 0, 0, []
        if args.resume:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
            epoch_start, global_step = validate_resume(checkpoint, identity, steps_per_epoch, args.epochs)
            model.load_state_dict(checkpoint["model_state"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            # PyTorch moves optimizer state onto parameter devices when loading.
            history = checkpoint["history"]
            print(json.dumps({"resumed_epoch": epoch_start, "optimizer_steps": global_step}), flush=True)
        elif latest.exists():
            raise FileExistsError("Checkpoint exists; specify --resume to continue it")
        status.update(status="running", total_optimizer_steps=total_steps, steps_per_epoch=steps_per_epoch,
                      gpu=torch.cuda.get_device_name(), gpu_capability=list(torch.cuda.get_device_capability()),
                      torch=torch.__version__,
                      gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                      training_identity=identity, completed_epochs=epoch_start, optimizer_steps=global_step,
                      resume=str(args.resume) if args.resume else None,
                      caveats=["BatchNorm uses microbatch 2; not identical to source batch 4",
                               "Fixed epoch-80 checkpoint, no validation-based model selection",
                               "ETA is an estimate; dense full-data scenes were absent from feasibility subset"])
        atomic_json(status_path, status)
        launched = time.monotonic()
        launch_step = global_step
        attempt = uuid.uuid4().hex[:8]
        initial_samples = []
        cuda_begin, cuda_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for epoch in range(epoch_start, args.epochs):
            epoch_seed = 7331 + epoch
            random.seed(epoch_seed); np.random.seed(epoch_seed); torch.manual_seed(epoch_seed)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=2, shuffle=True, num_workers=args.workers, pin_memory=True,
                drop_last=True, collate_fn=dataset.collate_batch, worker_init_fn=seed_worker,
                generator=torch.Generator().manual_seed(epoch_seed), persistent_workers=False)
            iterator = iter(loader)
            epoch_begin = time.monotonic()
            losses, step_times = [], []
            torch.cuda.reset_peak_memory_stats()
            csv_path = args.output / f"epoch_{epoch+1:03d}_{attempt}.csv"
            fields = ("epoch", "step_in_epoch", "global_step", "loss", "gradient_norm",
                      "learning_rate", "wall_ms", "cuda_ms", "points", "frames", "peak_allocated_gib")
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for step in range(steps_per_epoch):
                    begin = time.perf_counter()
                    cuda_begin.record()
                    scheduler.step(global_step)
                    optimizer.zero_grad()
                    micro_losses, frame_ids, point_count = [], [], 0
                    for micro in range(2):
                        batch = next(iterator)
                        frame_ids.extend(batch["frame_id"].tolist())
                        point_count += len(batch["points"])
                        load_data_to_gpu(batch)
                        returned, _, _ = model(batch)
                        loss = returned["loss"].mean()
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("Nonfinite loss")
                        micro_losses.append(float(loss.detach()))
                        (loss / 2).backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP,
                                                         error_if_nonfinite=True)
                    optimizer.step()
                    cuda_end.record()
                    cuda_end.synchronize()
                    cuda_elapsed = cuda_begin.elapsed_time(cuda_end)
                    elapsed = (time.perf_counter() - begin) * 1000
                    mean_loss = statistics.mean(micro_losses)
                    global_step += 1
                    losses.append(mean_loss); step_times.append(elapsed)
                    writer.writerow({"epoch": epoch + 1, "step_in_epoch": step + 1,
                                     "global_step": global_step, "loss": mean_loss,
                                     "gradient_norm": float(norm), "learning_rate": optimizer.lr,
                                     "wall_ms": elapsed, "cuda_ms": cuda_elapsed, "points": point_count,
                                     "frames": "|".join(frame_ids),
                                     "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
                    stream.flush()
                    if 10 < global_step <= 110:
                        initial_samples.append({"wall_ms": elapsed, "cuda_ms": cuda_elapsed,
                                                "loss": mean_loss, "frames": frame_ids})
                    if global_step == 110 and len(initial_samples) == 100:
                        wall = [row["wall_ms"] for row in initial_samples]
                        cuda = [row["cuda_ms"] for row in initial_samples]
                        diagnostic = {
                            "kind": "full_data_training_setup_diagnostic", "pipeline": "dsvt", "dataset": "kitti",
                            "warmup": 10, "measure": 100, "finite_training_steps": 110,
                            "median_step_ms": statistics.median(wall), "p95_step_ms": percentile(wall, .95),
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "training_loop_hours_estimate": statistics.mean(wall) * total_steps / 3_600_000,
                            "loss_first_measured": initial_samples[0]["loss"],
                            "loss_last_measured": initial_samples[-1]["loss"],
                            "unique_measured_training_frames": len({f for row in initial_samples for f in row["frames"]}),
                            "accuracy": "not evaluated", "phase_b_ready": False,
                            "caveat": "Initial full-data training steps; not convergence, inference latency or an Observation E1-E4. CUDA events include stream idle gaps."}
                        atomic_json(args.output / "initial_training_diagnostic.json", diagnostic)
                        result = ResultRow(
                            frame_id="official_train_initial_100_steps", backbone_precision="fp32",
                            stage="training_optimizer_step", measurement="data_forward_backward_optimizer",
                            latency_median_ms=statistics.median(wall), latency_p95_ms=percentile(wall, .95),
                            cuda_median_ms=statistics.median(cuda), repeats=100, warmup=10,
                            experiment="phase_a_dsvt_full_training_setup", pipeline="dsvt", dataset="kitti",
                            backend="pytorch").to_dict()
                        for result_path in (args.output / "initial_training_results.csv",
                                            Path("/workspace/results/csvs/2026-10-03_dsvt_full_training_setup.csv")):
                            result_path.parent.mkdir(parents=True, exist_ok=True)
                            with result_path.open("w", newline="") as result_stream:
                                result_writer = csv.DictWriter(result_stream, fieldnames=result)
                                result_writer.writeheader(); result_writer.writerow(result)
                    if step == 0 or global_step % 25 == 0:
                        completed_run = global_step - launch_step
                        mean_seconds = (time.monotonic() - launched) / completed_run
                        status.update(epoch=epoch + 1, step_in_epoch=step + 1, optimizer_steps=global_step,
                                      loss=mean_loss, learning_rate=optimizer.lr,
                                      median_recent_step_ms=statistics.median(step_times[-100:]),
                                      elapsed_this_launch_hours=(time.monotonic() - launched) / 3600,
                                      remaining_hours_estimate=(total_steps - global_step) * mean_seconds / 3600,
                                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                                      updated_utc=datetime.now(timezone.utc).isoformat())
                        atomic_json(status_path, status)
                        print(json.dumps({key: status[key] for key in
                              ("epoch", "step_in_epoch", "optimizer_steps", "loss",
                               "remaining_hours_estimate", "peak_allocated_gib")}), flush=True)
            # Every training example must occur exactly once per epoch.
            try:
                next(iterator)
                raise RuntimeError("Unexpected extra microbatch")
            except StopIteration:
                pass
            del iterator, loader
            history.append({"epoch": epoch + 1, "optimizer_steps": global_step,
                            "mean_loss": statistics.mean(losses), "median_loss": statistics.median(losses),
                            "median_step_ms": statistics.median(step_times),
                            "epoch_seconds": time.monotonic() - epoch_begin,
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
            save_checkpoint(latest, model, optimizer, epoch + 1, global_step, identity, history)
            atomic_json(args.output / "epochs.json", history)
            status.update(completed_epochs=epoch + 1, latest_checkpoint=str(latest),
                          latest_checkpoint_sha256=sha(latest))
            atomic_json(status_path, status)
            print(json.dumps({"checkpoint_saved": str(latest), **history[-1]}), flush=True)
            if stop[0]:
                status["status"] = "stopped_at_epoch_boundary"
                break
        else:
            final = args.checkpoints / "checkpoint_epoch_80.pth"
            # A local hard link avoids an extra copy; both names remain ignored by git.
            if final.exists():
                final.unlink()
            os.link(latest, final)
            status.update(status="completed", final_checkpoint=str(final),
                          final_checkpoint_sha256=sha(final),
                          finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(status_path, status)
    except Exception as exc:
        import traceback
        status.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)},
                      failed_utc=datetime.now(timezone.utc).isoformat(), traceback=traceback.format_exc())
        atomic_json(status_path, status)
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("weights/dsvt_kitti"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=80, choices=[80])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.workers <= 8:
        parser.error("Use 0–8 data loading workers")
    for key in ("manifest", "config", "output", "checkpoints", "resume"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    run(args)

if __name__ == "__main__":
    main()
