"""Fetch only selected official KITTI ZIP members using HTTP ranges (Docker only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import zlib
from pathlib import Path

import gdown
import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

COMMIT = "233f849829b6ac19afb8af8837a0246890908755"
RAW = f"https://raw.githubusercontent.com/open-mmlab/OpenPCDet/{COMMIT}"
KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
CHECKPOINT_ID = "1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_frames(train, val, count=50, calibration_count=50, seed=7331):
    if set(train) & set(val):
        raise ValueError("Official train/validation splits overlap")
    if not 50 <= count <= 100 or calibration_count < 1:
        raise ValueError("Pilot requires 50–100 eval frames and positive calibration count")
    rng = random.Random(seed)
    return sorted(rng.sample(val, count)), sorted(rng.sample(train, calibration_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--weights", type=Path, default=Path("weights/pointpillar.pth"))
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--calibration-frames", type=int, default=50)
    parser.add_argument("--manifest", type=Path,
                        default=Path("experiments/phase_0_pilot/data_manifest.json"))
    args = parser.parse_args()
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])))
    splits = {}
    for split in ("train", "val"):
        response = session.get(f"{RAW}/data/kitti/ImageSets/{split}.txt", timeout=60)
        response.raise_for_status()
        splits[split] = response.text.split()
    evaluation, calibration = select_frames(splits["train"], splits["val"],
                                            args.frames, args.calibration_frames)
    ids = sorted(evaluation + calibration)
    manifest = dict(openpcdet_commit=COMMIT, seed=7331, evaluation_ids=evaluation,
                    calibration_ids=calibration, files=[], sources={})
    for kind, extension in (("velodyne", "bin"), ("calib", "txt"),
                            ("image_2", "png"), ("label_2", "txt")):
        archive = {"image_2": "image_2", "label_2": "label_2"}.get(kind, kind)
        url = f"{KITTI}/data_object_{archive}.zip"
        manifest["sources"][kind] = url
        print(f"Opening official {kind} archive (range requests only)", flush=True)
        with RemoteZip(url, session=session, timeout=120) as remote:
            for index, frame in enumerate(ids):
                member = f"training/{kind}/{frame}.{extension}"
                info = remote.getinfo(member)
                destination = args.root / member
                valid = False
                if destination.exists():
                    data = destination.read_bytes()
                    valid = len(data) == info.file_size and zlib.crc32(data) == info.CRC
                if not valid:
                    data = remote.read(member)  # ZipFile validates the archive CRC.
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(destination.suffix + ".partial")
                    temporary.write_bytes(data)
                    temporary.replace(destination)
                manifest["files"].append(dict(path=member, bytes=info.file_size,
                                              sha256=sha256(destination)))
                if (index + 1) % 10 == 0:
                    print(f"  {kind}: {index + 1}/{len(ids)} verified", flush=True)
    split_dir = args.root / "ImageSets"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in (("pilot_val", evaluation), ("pilot_calibration", calibration)):
        (split_dir / f"{name}.txt").write_text("\n".join(frames) + "\n")
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    if not args.weights.exists():
        temporary = args.weights.with_suffix(".pth.partial")
        result = gdown.download(id=CHECKPOINT_ID, output=str(temporary), quiet=False)
        if not result or temporary.stat().st_size < 1_000_000:
            raise RuntimeError("Official checkpoint download failed")
        temporary.replace(args.weights)
    manifest["checkpoint"] = dict(path=str(args.weights), sha256=sha256(args.weights),
        source=f"https://drive.google.com/file/d/{CHECKPOINT_ID}/view")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(ids)} frames and checkpoint; manifest: {args.manifest}")


if __name__ == "__main__":
    main()
