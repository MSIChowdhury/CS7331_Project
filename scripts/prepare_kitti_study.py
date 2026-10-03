"""Prepare frozen Phase A KITTI roles and optionally fetch selected official files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import zlib

import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.prepare_pilot_data import COMMIT, KITTI
from src.data.kitti_manifest import (KINDS, SPLIT_HASHES, availability, select_roles,
                                     sha256, verify_files)


def fetch_kind(kind, frames, root, deadline):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])))
    records = []
    with session, RemoteZip(f"{KITTI}/data_object_{kind}.zip", session=session,
                            timeout=60) as archive:
        for index, frame in enumerate(frames):
            if time.monotonic() > deadline:
                raise TimeoutError("Download time budget reached; rerun with a fresh output")
            relative = f"training/{kind}/{frame}.{KINDS[kind]}"
            info = archive.getinfo(relative)
            path = root / relative
            valid = path.is_file() and path.stat().st_size == info.file_size
            if valid:
                valid = zlib.crc32(path.read_bytes()) == info.CRC
            if not valid:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".partial")
                temporary.write_bytes(archive.read(relative))
                temporary.replace(path)
            records.append({"path": relative, "bytes": info.file_size,
                            "sha256": sha256(path), "zip_crc32": info.CRC})
            if (index + 1) % 25 == 0:
                print(f"{kind}: {index + 1}/{len(frames)} verified", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep-frames", type=int, default=200)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-scope", choices=("selected", "full-validation"), default="selected")
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--max-download-minutes", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 4 <= args.download_workers <= 16:
        raise ValueError("Download workers must be 4–16")
    if not 1 <= args.max_download_minutes <= 180:
        raise ValueError("Download budget must be 1–180 minutes")
    split_root = Path("/opt/OpenPCDet/data/kitti/ImageSets")
    splits = {}
    for name, expected in SPLIT_HASHES.items():
        path = split_root / (name + ".txt")
        if sha256(path) != expected:
            raise ValueError("Pinned official split changed: " + name)
        splits[name] = path.read_text().split()
    pilot = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    roles = select_roles(splits["train"], splits["val"], pilot, args.sweep_frames)
    split_dir = args.root / "ImageSets"
    for name, ids in roles.items():
        path = split_dir / ("bmq_" + name + ".txt")
        if path.exists() and path.read_text() != "\n".join(ids) + "\n":
            raise ValueError("Refusing to change existing frozen split: " + str(path))
    args.output.mkdir(parents=True)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "study_data_setup", "dataset": "kitti", "pipeline": ["pointpillars", "second", "dsvt"],
        "openpcdet_commit": COMMIT, "seed": 7331, "roles": roles,
        "official_split_hashes": SPLIT_HASHES, "root": str(args.root),
        "download_scope": args.download_scope,
        "files": [], "errors": [],
        "notes": ["No training, accuracy evaluation or latency experiment.",
                  "Full val accuracy is dataset-native reporting after settings freeze; it contains development frames.",
                  "Controller-test reporting uses the separate frozen 500-frame test pool."],
    }
    manifest_path = args.output / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    download_roles = ("full_validation", "controller_train") if args.download_scope == "full-validation" else ("sweep", "calibration")
    frames = sorted(set().union(*(set(roles[r]) for r in download_roles)))
    if args.download:
        deadline = time.monotonic() + args.max_download_minutes * 60
        chunks = args.download_workers // 4
        with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
            jobs = {(kind, part): executor.submit(fetch_kind, kind, frames[part::chunks], args.root, deadline)
                    for kind in KINDS for part in range(chunks)}
            for (kind, part), job in jobs.items():
                try:
                    manifest["files"].extend(job.result())
                except Exception as exc:
                    manifest["errors"].append({"archive": kind, "part": part, "error": str(exc)})
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        for frame in frames:
            for kind, ext in KINDS.items():
                relative = f"training/{kind}/{frame}.{ext}"
                path = args.root / relative
                if path.is_file():
                    manifest["files"].append({"path": relative, "bytes": path.stat().st_size,
                                              "sha256": sha256(path)})
    manifest["availability"] = {name: availability(args.root, ids) for name, ids in roles.items()}
    manifest["integrity"] = verify_files(args.root, manifest["files"])
    manifest["selected_data_ready"] = (
        bool(manifest["files"]) and manifest["integrity"]["status"] == "passed"
        and not manifest["errors"] and all(manifest["availability"][r]["complete"]
                                          for r in ("sweep", "calibration")))
    manifest["full_validation_ready"] = manifest["availability"]["full_validation"]["complete"]
    manifest["phase_b_ready"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    split_dir = args.root / "ImageSets"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in roles.items():
        path = split_dir / ("bmq_" + name + ".txt")
        content = "\n".join(ids) + "\n"
        if path.exists() and path.read_text() != content:
            raise ValueError("Refusing to change existing frozen split: " + str(path))
        path.write_text(content)
    print(json.dumps({key: manifest[key] for key in
                     ("selected_data_ready", "full_validation_ready", "availability", "errors")}, indent=2))
    if not manifest["selected_data_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
