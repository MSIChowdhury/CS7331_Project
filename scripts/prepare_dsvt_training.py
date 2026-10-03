"""Prepare the complete official KITTI training split for the approved DSVT run."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import threading
import time
import zipfile
import zlib

import numpy as np
import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.prepare_pilot_data import COMMIT, KITTI
from scripts.probe_dsvt_training import CANDIDATE, KINDS, PLANE_SOURCE, sha

SPLIT_HASHES = {
    "train": "b6417a1d9b18c8fdb085128e633d28ff321b7674a6d1b3841b8f43d865b281cb",
    "val": "657ac4bcc1e156e5b106a4ca18e1f88e012787ea1d2b5d0adeea97fee903fa86",
}

def atomic_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)

def official_splits(directory):
    splits = {}
    for name, expected in SPLIT_HASHES.items():
        path = directory / (name + ".txt")
        if sha(path) != expected:
            raise ValueError("Official split changed: " + name)
        splits[name] = path.read_text().split()
        if len(splits[name]) != len(set(splits[name])):
            raise ValueError("Duplicate split IDs")
    if set(splits["train"]) & set(splits["val"]):
        raise ValueError("Train/validation overlap")
    return splits

def verified_bytes(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return None
    content = path.read_bytes()
    return content if zlib.crc32(content) == info.CRC else None

def fetch_group(kind, frames, root, cache, progress, part):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])))
    url = f"{KITTI}/data_object_{kind}.zip"
    records = []
    with session:
        if kind in ("calib", "label_2"):
            response = session.get(url, timeout=120)
            response.raise_for_status()
            archive = zipfile.ZipFile(io.BytesIO(response.content))
        else:
            archive = RemoteZip(url, session=session, timeout=90)
        with archive:
            for index, frame in enumerate(frames):
                relative = f"training/{kind}/{frame}.{KINDS[kind]}"
                info = archive.getinfo(relative)
                path, cached = root / relative, cache / relative
                content = verified_bytes(path, info)
                origin = "verified_local"
                if content is None:
                    content = verified_bytes(cached, info)
                    if content is not None:
                        if path.is_symlink():
                            path.unlink()
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.symlink_to(cached)
                        origin = "verified_cache"
                    else:
                        content = archive.read(relative)
                        if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
                            raise ValueError("Archive CRC/size failure: " + relative)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_name(path.name + ".download")
                        temporary.write_bytes(content)
                        temporary.replace(path)
                        origin = "official_download"
                records.append({"path": relative, "bytes": len(content),
                                "sha256": hashlib.sha256(content).hexdigest(),
                                "zip_crc32": info.CRC, "origin": origin})
                progress(kind, part, index + 1, len(frames))
    return records

def prepare_recipe(root, output, frames):
    import yaml
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    audit = json.loads((CANDIDATE / "source_audit.json").read_text())
    for item in audit["candidate_files"]:
        if sha(CANDIDATE / item["path"]) != item["sha256"]:
            raise ValueError("Pinned DSVT candidate changed")
    previous = Path.cwd()
    try:
        os.chdir(CANDIDATE.resolve())
        cfg = cfg_from_yaml_file("cfgs/kitti_models/second_with_DSVT_pillar.yaml", EasyDict())
    finally:
        os.chdir(previous)
    cfg.DATA_CONFIG.pop("_BASE_CONFIG_", None)
    cfg.DATA_CONFIG.DATA_PATH = str(root)
    cfg.DATA_CONFIG.INFO_PATH = EasyDict(train=["kitti_infos_train.pkl"], test=[])
    # Fixed training schedule; validation never chooses the checkpoint or settings.
    cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU = 2
    config_path = output / "training_config.yaml"
    config_path.write_text(yaml.safe_dump(json.loads(json.dumps(cfg)), sort_keys=False))
    planes = Path("data/dsvt_feasibility/downloads/road_planes.zip").resolve()
    if not planes.is_file():
        raise FileNotFoundError("Verified feasibility road-plane archive is missing")
    probe_provenance = json.loads(Path(
        "experiments/phase_a_setup/2026-10-03-dsvt-training-ready-probe/data_provenance.json"
    ).read_text())
    if sha(planes) != probe_provenance["road_planes_archive_sha256"]:
        raise ValueError("Road-plane archive changed since the verified feasibility probe")
    records = []
    with zipfile.ZipFile(planes) as archive:
        for frame in frames:
            content = archive.read(f"planes/{frame}.txt")
            coefficients = np.array([float(x) for x in content.decode().splitlines()[3].split()])
            if coefficients.shape != (4,) or not np.isfinite(coefficients).all() or np.linalg.norm(coefficients[:3]) == 0:
                raise ValueError("Invalid road plane: " + frame)
            path = root / "training/planes" / (frame + ".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            records.append({"frame": frame, "sha256": hashlib.sha256(content).hexdigest()})
    dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=root)
    dataset.set_split("train")
    print("Preparing full training metadata and ground-truth database", flush=True)
    infos = dataset.get_infos(num_workers=8, count_inside_pts=False, sample_id_list=frames)
    with (root / "kitti_infos_train.pkl").open("wb") as stream:
        pickle.dump(infos, stream)
    dataset.create_groundtruth_database(root / "kitti_infos_train.pkl", cfg.CLASS_NAMES, split="train")
    with (root / "kitti_dbinfos_train.pkl").open("rb") as stream:
        db = pickle.load(stream)
    if any(not db.get(name) for name in cfg.CLASS_NAMES):
        raise ValueError("A detector class has no full-training augmentation objects")
    return {"config_sha256": sha(config_path),
            "infos_sha256": sha(root / "kitti_infos_train.pkl"),
            "dbinfos_sha256": sha(root / "kitti_dbinfos_train.pkl"),
            "road_planes_source": PLANE_SOURCE, "road_planes_archive_sha256": sha(planes),
            "road_planes": records, "groundtruth_objects": {k: len(v) for k, v in db.items()},
            "recipe_changes": ["microbatch 2 and accumulation 2; effective batch 4",
                               "BatchNorm statistics use 2 examples rather than the original 4"]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dsvt_training"))
    parser.add_argument("--cache", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, cache, output = args.root.resolve(), args.cache.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True); root.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "data_manifest.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text()).get("status") == "ready":
        raise FileExistsError("Prepared dataset already frozen; use it rather than overwrite")
    splits = official_splits(Path("/opt/OpenPCDet/data/kitti/ImageSets"))
    frames = splits["train"]
    if len(frames) != 3712:
        raise ValueError("Expected exactly 3712 official training frames")
    if shutil.disk_usage(root).free < 30 * 2**30:
        raise OSError("At least 30 GiB of free workspace space required")
    split_dir = root / "ImageSets"; split_dir.mkdir(exist_ok=True)
    for name, ids in splits.items():
        (split_dir / (name + ".txt")).write_text("\n".join(ids) + "\n")
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "kind": "dsvt_full_training_data", "status": "preparing",
                "pipeline": "dsvt", "dataset": "kitti", "root": str(root),
                "openpcdet_commit": COMMIT, "official_split_hashes": SPLIT_HASHES,
                "train_frames": frames, "training_validation_disjoint": True,
                "files": [], "errors": [], "download_progress": {},
                "approval": "User: Approved do it and show me; 80 epochs and additional ~28 GPU-hours",
                "phase_b_ready": False}
    atomic_json(manifest_path, manifest)
    lock = threading.Lock()
    last_report = [0.0]
    def progress(kind, part, completed, total):
        with lock:
            manifest["download_progress"][f"{kind}_{part}"] = {"completed": completed, "total": total}
            if time.monotonic() - last_report[0] > 15 or completed == total:
                atomic_json(manifest_path, manifest)
                print(json.dumps({"verified_files": sum(x["completed"] for x in manifest["download_progress"].values()),
                                  "required_files": 4 * len(frames)}), flush=True)
                last_report[0] = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=18) as pool:
            jobs = []
            for kind in KINDS:
                chunks = 1 if kind in ("calib", "label_2") else 8
                jobs.extend(pool.submit(fetch_group, kind, frames[part::chunks], root, cache, progress, part)
                            for part in range(chunks))
            for job in as_completed(jobs):
                records = job.result()
                with lock:
                    manifest["files"].extend(records)
                    atomic_json(manifest_path, manifest)
        if len(manifest["files"]) != 4 * len(frames):
            raise ValueError("Incomplete training inputs")
        manifest["files"].sort(key=lambda x: x["path"])
        manifest["recipe"] = prepare_recipe(root, output, frames)
        manifest["status"] = "ready"
        manifest["ready_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        atomic_json(manifest_path, manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "ready_utc", "training_validation_disjoint")}), flush=True)

if __name__ == "__main__":
    main()
