"""Freeze official nuScenes trainval roles and exact ten-sweep file dependencies."""
import hashlib
import json
from pathlib import Path
import random
import numpy as np


def scene_split_identity():
    from nuscenes.utils.splits import train, val
    payload = json.dumps({"train": sorted(train), "val": sorted(val)}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def select_roles(train_tokens, val_tokens, seed=7331):
    train, val = sorted(train_tokens), sorted(val_tokens)
    if len(train) != len(set(train)) or len(val) != len(set(val)) or set(train) & set(val):
        raise ValueError("Duplicated or overlapping nuScenes train/val tokens")
    if len(train) != 28130 or len(val) != 6019:
        raise ValueError("Complete trainval requires 28,130 train and 6,019 val keyframes")
    rng = random.Random(seed)
    training = rng.sample(train, 250); heldout = rng.sample(val, 750)
    return {"controller_train": sorted(training), "calibration": sorted(training[:100]),
            "controller_validation": sorted(heldout[:250]), "controller_test": sorted(heldout[250:]),
            "sweep": sorted(heldout[250:450]), "full_validation": val}


def lidar_dependencies(infos):
    result = set()
    for info in infos:
        if len(info["sweeps"]) != 9:
            raise ValueError("Pinned ten-sweep model requires nine auxiliary sweeps")
        for path in [info["lidar_path"], *[sweep["lidar_path"] for sweep in info["sweeps"]]]:
            value = Path(path)
            if value.is_absolute() or ".." in value.parts:
                raise ValueError("Unsafe LiDAR dependency path")
            result.add(str(value))
    return sorted(result)


def frame_seed(token):
    return int.from_bytes(hashlib.sha256(("7331:" + token).encode()).digest()[:4], "little")


class numpy_frame_seed:
    """Use native shuffle/sweep primitives deterministically per frame."""
    def __init__(self, token):
        self.token = token
    def __enter__(self):
        self.state = np.random.get_state()
        np.random.seed(frame_seed(self.token))
    def __exit__(self, *args):
        np.random.set_state(self.state)
