"""Frozen KITTI roles and file integrity; no detector evaluation."""
from pathlib import Path
import hashlib
import random

KINDS = {"velodyne": "bin", "calib": "txt", "image_2": "png", "label_2": "txt"}
SPLIT_HASHES = {
    "train": "b6417a1d9b18c8fdb085128e633d28ff321b7674a6d1b3841b8f43d865b281cb",
    "val": "657ac4bcc1e156e5b106a4ca18e1f88e012787ea1d2b5d0adeea97fee903fa86",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_roles(roles, train, val, pilot):
    train, val = set(train), set(val)
    if train & val:
        raise ValueError("Official train/val overlap")
    for name, ids in roles.items():
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate IDs: " + name)
        if not set(ids) <= (train if name in ("controller_train", "calibration") else val):
            raise ValueError("Wrong official split: " + name)
    for a, b in (("controller_train", "controller_validation"),
                 ("controller_train", "controller_test"),
                 ("controller_validation", "controller_test")):
        if set(roles[a]) & set(roles[b]):
            raise ValueError("Controller roles overlap")
    if not set(roles["calibration"]) <= set(roles["controller_train"]):
        raise ValueError("Calibration must use training data")
    if not set(roles["sweep"]) <= set(roles["controller_test"]):
        raise ValueError("Sweep must use the frozen test pool")
    if any(set(roles[k]) & set(pilot["evaluation_ids"])
           for k in ("controller_validation", "controller_test", "sweep")):
        raise ValueError("Pilot evaluation leaked into held-out roles")
    if set(roles["controller_train"]) & set(pilot["calibration_ids"]):
        raise ValueError("Pilot calibration leaked into new controller training")
    for name, count in (("controller_train", 250), ("calibration", 100),
                        ("controller_validation", 250), ("controller_test", 500)):
        if len(roles[name]) != count:
            raise ValueError("Incorrect frozen role size: " + name)
    if not 200 <= len(roles["sweep"]) <= 500 or set(roles["full_validation"]) != val:
        raise ValueError("Incomplete sweep/full-validation membership")


def select_roles(train, val, pilot, sweep_frames=200, seed=7331):
    if not 200 <= sweep_frames <= 500:
        raise ValueError("Sweep requires 200–500 frames")
    if len(train) != len(set(train)) or len(val) != len(set(val)) or set(train) & set(val):
        raise ValueError("Invalid official splits")
    rng = random.Random(seed)
    training = rng.sample(sorted(set(train) - set(pilot["calibration_ids"])), 250)
    heldout = rng.sample(sorted(set(val) - set(pilot["evaluation_ids"])), 750)
    roles = {
        "controller_train": sorted(training),
        "calibration": sorted(training[:100]),
        "controller_validation": sorted(heldout[:250]),
        "controller_test": sorted(heldout[250:]),
        "sweep": sorted(heldout[250:250 + sweep_frames]),
        "full_validation": sorted(val),
    }
    validate_roles(roles, train, val, pilot)
    return roles


def frame_paths(frame):
    return [f"training/{kind}/{frame}.{ext}" for kind, ext in KINDS.items()]


def availability(root, ids):
    missing = [relative for frame in ids for relative in frame_paths(frame)
               if not (Path(root) / relative).is_file()]
    return {"frames": len(ids), "missing_files": len(missing),
            "missing_examples": missing[:10], "complete": not missing}


def verify_files(root, records):
    errors = [] if records else [{"path": "", "reason": "empty file manifest"}]
    seen = set()
    for item in records:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in seen:
            errors.append({"path": str(relative), "reason": "unsafe or duplicate path"})
            continue
        seen.add(str(relative))
        path = Path(root) / relative
        if not path.is_file():
            errors.append({"path": str(relative), "reason": "missing"})
        elif path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            errors.append({"path": str(relative), "reason": "integrity mismatch"})
    return {"status": "passed" if not errors else "blocked",
            "checked_files": len(records), "error_count": len(errors), "errors": errors[:20]}
