"""Resume official nuScenes trainval metadata + all LiDAR sweeps in Docker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
import requests

BUCKET = "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com"
PREFIX = "public/v1.0/"
ARCHIVES = ["v1.0-trainval_meta.tgz"] + [f"v1.0-trainval{i:02d}_blobs_lidar.tgz" for i in range(1, 11)]
PART_BYTES = 8 * 1024 * 1024


def archive_digests(path):
    """S3 published multipart ETag uses 8-MiB parts for these pinned objects."""
    sha = hashlib.sha256()
    parts = []
    with Path(path).open("rb") as stream:
        while data := stream.read(PART_BYTES):
            sha.update(data)
            parts.append(hashlib.md5(data).digest())
    etag = hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts))
    return sha.hexdigest(), etag


def safe_member(member):
    path = PurePosixPath(member.name)
    return (not path.is_absolute() and ".." not in path.parts
            and (member.isfile() or member.isdir())
            and not member.issym() and not member.islnk())


def extract_archive(archive, root):
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            if not safe_member(member):
                raise ValueError("Unsafe archive member: " + member.name)
            destination = root / member.name
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".extracting")
            with stream.extractfile(member) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            if temporary.stat().st_size != member.size:
                raise ValueError("Incomplete extracted file: " + member.name)
            temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    cache = args.root / "archives"; cache.mkdir(exist_ok=True)
    response = requests.get(BUCKET, params={"list-type": "2", "prefix": PREFIX, "max-keys": 1000}, timeout=30)
    response.raise_for_status()
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    objects = {}
    for node in ET.fromstring(response.content).findall("s:Contents", ns):
        name = PurePosixPath(node.findtext("s:Key", namespaces=ns)).name
        if name in ARCHIVES:
            objects[name] = {"key": node.findtext("s:Key", namespaces=ns),
                             "bytes": int(node.findtext("s:Size", namespaces=ns)),
                             "etag": node.findtext("s:ETag", namespaces=ns).strip('"')}
    if set(objects) != set(ARCHIVES):
        raise ValueError("Official bucket lacks the complete expected archive set")
    total = sum(x["bytes"] for x in objects.values())
    previous_path = args.root / "download_manifest.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    if previous and previous.get("objects") != objects:
        raise ValueError("Official archive identities changed; review existing download")
    remaining = sum(max(0, x["bytes"] - max(
        (cache / name).stat().st_size if (cache / name).exists() else 0,
        (cache / (name + ".part")).stat().st_size if (cache / (name + ".part")).exists() else 0))
        for name, x in objects.items())
    if shutil.disk_usage(args.root).free < remaining + 2 * total + 10 * 1024**3:
        raise RuntimeError("Insufficient disk headroom for archives and extracted trainval LiDAR")
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "source": "https://registry.opendata.aws/motional-nuscenes/",
              "bucket": BUCKET, "scope": "Full trainval metadata and LiDAR keyframes/non-keyframe sweeps",
              "objects": objects, "total_archive_bytes": total,
              "archives": previous.get("archives", {}), "experimental_results": False}
    lock = threading.Lock()
    def save():
        record["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = previous_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(previous_path)
    save()
    def download(name):
        obj = objects[name]
        target, partial = cache / name, cache / (name + ".part")
        deadline = time.monotonic() + 4 * 3600 - 60
        if not target.exists():
            for attempt in range(6):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > obj["bytes"]:
                    raise ValueError("Oversized partial download: " + name)
                if offset == obj["bytes"]:
                    break
                headers = {"If-Match": '"' + obj["etag"] + '"'}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                try:
                    with requests.get(BUCKET + "/" + obj["key"], headers=headers,
                                      stream=True, timeout=(30, 60)) as remote:
                        remote.raise_for_status()
                        if remote.headers.get("ETag", "").strip('"') != obj["etag"]:
                            raise ValueError("Remote identity changed: " + name)
                        if offset and (remote.status_code != 206 or not remote.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                            raise ValueError("Server did not honor exact resume offset")
                        last_report = time.monotonic()
                        with partial.open("ab" if offset else "wb") as stream:
                            for chunk in remote.iter_content(8 * 1024 * 1024):
                                if time.monotonic() >= deadline:
                                    raise TimeoutError("Download stopped at four-hour boundary; resume supported")
                                stream.write(chunk); offset += len(chunk)
                                if time.monotonic() - last_report > 15:
                                    stream.flush()
                                    with lock:
                                        record["archives"][name] = {"status": "downloading", "downloaded_bytes": offset,
                                                                   "total_bytes": obj["bytes"]}
                                        save()
                                    print(json.dumps({"archive": name, "downloaded_gb": round(offset / 1e9, 2),
                                                      "total_gb": round(obj["bytes"] / 1e9, 2)}), flush=True)
                                    last_report = time.monotonic()
                    if partial.stat().st_size != obj["bytes"]:
                        raise requests.ConnectionError("Short archive")
                    break
                except requests.RequestException:
                    if attempt == 5: raise
                    time.sleep(min(2**attempt, 20))
            digest, etag = archive_digests(partial)
            if etag != obj["etag"]:
                raise ValueError("Published S3 multipart checksum mismatch: " + name)
            partial.replace(target)
        if target.stat().st_size != obj["bytes"]:
            raise ValueError("Downloaded archive length mismatch")
        digest, etag = archive_digests(target)
        if etag != obj["etag"]:
            raise ValueError("Published S3 multipart checksum mismatch: " + name)
        old = record["archives"].get(name, {})
        if old.get("status") != "extracted" or old.get("sha256") != digest:
            with lock:
                record["archives"][name] = {"status": "extracting", "bytes": obj["bytes"],
                                           "sha256": digest, "published_etag_verified": True}
                save()
            extract_archive(target, args.root)
        with lock:
            record["archives"][name] = {"status": "extracted", "bytes": obj["bytes"],
                                       "sha256": digest, "published_etag_verified": True}
            save()
        print(json.dumps({"archive": name, "status": "extracted", "sha256": digest}), flush=True)
    try:
        # Metadata first makes the official split/table audit possible immediately.
        download(ARCHIVES[0])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(download, ARCHIVES[1:]))
        record.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        save()

if __name__ == "__main__":
    main()
