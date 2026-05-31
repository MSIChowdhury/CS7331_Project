"""KITTI Odometry loader for LiDAR, image path, and pose synchronization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

logger = logging.getLogger(__name__)

TRAIN_SEQUENCES = [0, 1, 2, 3, 4, 5, 6]
EVAL_SEQUENCES = [7, 8, 9, 10]


@dataclass
class KITTIFrame:
    sequence: int
    frame_idx: int
    points: np.ndarray
    pose: np.ndarray | None
    image_path: Path | None = None

    @property
    def xyz(self) -> np.ndarray:
        return self.points[:, :3]

    @property
    def n_points(self) -> int:
        return int(len(self.points))


class KITTILoader:
    def __init__(self, root: Path = Path("/data/kitti")) -> None:
        self.root = Path(root)
        if not self.root.exists():
            logger.warning("KITTI root %s does not exist; mount it read-only at /data/kitti", self.root)

    def velodyne_dir(self, sequence: int) -> Path:
        return self.root / "sequences" / f"{sequence:02d}" / "velodyne"

    def image_dir(self, sequence: int, stream: str = "image_2") -> Path:
        return self.root / "sequences" / f"{sequence:02d}" / stream

    def poses_file(self, sequence: int) -> Path:
        return self.root / "poses" / f"{sequence:02d}.txt"

    def load_poses(self, sequence: int) -> np.ndarray | None:
        path = self.poses_file(sequence)
        if not path.exists():
            return None
        raw = np.loadtxt(path, dtype=np.float64)
        poses = np.zeros((len(raw), 4, 4), dtype=np.float64)
        poses[:, :3, :] = raw.reshape(len(raw), 3, 4)
        poses[:, 3, 3] = 1.0
        return poses

    @staticmethod
    def load_bin(path: Path) -> np.ndarray:
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)

    def iter_sequence(self, sequence: int, include_images: bool = True) -> Iterator[KITTIFrame]:
        velodyne = self.velodyne_dir(sequence)
        if not velodyne.exists():
            raise FileNotFoundError(f"Velodyne directory not found: {velodyne}")
        pose_array = self.load_poses(sequence)
        image_root = self.image_dir(sequence)
        for idx, bin_path in enumerate(sorted(velodyne.glob("*.bin"))):
            image_path = image_root / f"{idx:06d}.png"
            yield KITTIFrame(
                sequence=sequence,
                frame_idx=idx,
                points=self.load_bin(bin_path),
                pose=pose_array[idx] if pose_array is not None and idx < len(pose_array) else None,
                image_path=image_path if include_images and image_path.exists() else None,
            )

    def iter_split(self, split: str) -> Iterator[KITTIFrame]:
        if split == "train":
            sequences = TRAIN_SEQUENCES
        elif split == "eval":
            sequences = EVAL_SEQUENCES
        elif split == "all":
            sequences = TRAIN_SEQUENCES + EVAL_SEQUENCES
        else:
            raise ValueError("split must be train, eval, or all")

        for sequence in sequences:
            try:
                yield from self.iter_sequence(sequence)
            except FileNotFoundError:
                logger.warning("Sequence %02d is unavailable; skipping", sequence)

    @staticmethod
    def relative_transform(source_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
        return target_pose @ np.linalg.inv(source_pose)
