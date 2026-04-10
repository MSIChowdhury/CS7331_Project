"""
kitti_loader.py — KITTI Odometry Dataset Loader
================================================
Loads KITTI Velodyne LiDAR binary files (.bin) and ground truth poses.

Dataset structure (mounted at /data/kitti inside Docker):
  /data/kitti/
    sequences/
      00/
        velodyne/  ← .bin files (float32: x, y, z, intensity)
        calib.txt
      ...
      10/
    poses/
      00.txt       ← ground truth poses (4x4 transforms, row-major)
      ...

Sequences 00-06: used for bandit training
Sequences 07-10: held out for evaluation (never seen during training)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

logger = logging.getLogger(__name__)

TRAINING_SEQUENCES   = [0, 1, 2, 3, 4, 5, 6]
EVALUATION_SEQUENCES = [7, 8, 9, 10]
KITTI_ROOT_DEFAULT   = Path("/data/kitti")


@dataclass
class KITTIFrame:
    """A single LiDAR scan with metadata."""
    sequence:  int
    frame_idx: int
    points:    np.ndarray   # (N, 4) float32: x, y, z, intensity
    pose:      Optional[np.ndarray]  # (4, 4) float64: ground truth transform (if available)

    @property
    def xyz(self) -> np.ndarray:
        """Return (N, 3) float32 XYZ coordinates (drop intensity)."""
        return self.points[:, :3]

    @property
    def n_points(self) -> int:
        return len(self.points)


@dataclass
class KITTISequence:
    """Metadata for one KITTI sequence."""
    sequence_id: int
    n_frames: int
    velodyne_dir: Path
    poses: Optional[np.ndarray]  # (N, 4, 4) transforms


class KITTILoader:
    """
    Lazy loader for KITTI Odometry sequences.

    Yields frames one at a time to avoid loading all 22GB into memory.
    """

    def __init__(
        self,
        kitti_root: Path = KITTI_ROOT_DEFAULT,
        sequences: Optional[list[int]] = None,
    ) -> None:
        self.root = Path(kitti_root)
        self.sequences = sequences or (TRAINING_SEQUENCES + EVALUATION_SEQUENCES)
        self._verify_root()

    def _verify_root(self) -> None:
        if not self.root.exists():
            logger.warning(
                "KITTI root %s does not exist. "
                "Mount with: -v /path/to/kitti:/data/kitti:ro",
                self.root
            )
        else:
            logger.info("KITTI root: %s", self.root)

    def _velodyne_dir(self, seq: int) -> Path:
        return self.root / "sequences" / f"{seq:02d}" / "velodyne"

    def _poses_file(self, seq: int) -> Path:
        return self.root / "poses" / f"{seq:02d}.txt"

    def _load_poses(self, seq: int) -> Optional[np.ndarray]:
        """Load ground truth poses as (N, 4, 4) array."""
        path = self._poses_file(seq)
        if not path.exists():
            return None
        poses_raw = np.loadtxt(path, dtype=np.float64)  # (N, 12)
        n = len(poses_raw)
        poses = np.zeros((n, 4, 4), dtype=np.float64)
        poses[:, :3, :] = poses_raw.reshape(n, 3, 4)
        poses[:, 3, 3] = 1.0
        return poses

    def _load_bin(self, path: Path) -> np.ndarray:
        """Load a single Velodyne .bin file → (N, 4) float32."""
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)

    def sequence_info(self, seq: int) -> KITTISequence:
        vdir = self._velodyne_dir(seq)
        if not vdir.exists():
            raise FileNotFoundError(f"Velodyne dir not found: {vdir}")
        bin_files = sorted(vdir.glob("*.bin"))
        poses = self._load_poses(seq)
        return KITTISequence(
            sequence_id=seq,
            n_frames=len(bin_files),
            velodyne_dir=vdir,
            poses=poses,
        )

    def iter_sequence(self, seq: int) -> Iterator[KITTIFrame]:
        """Yield frames from a single sequence in order."""
        vdir = self._velodyne_dir(seq)
        if not vdir.exists():
            raise FileNotFoundError(f"Velodyne dir not found: {vdir}")

        bin_files = sorted(vdir.glob("*.bin"))
        poses = self._load_poses(seq)

        for idx, bin_path in enumerate(bin_files):
            points = self._load_bin(bin_path)
            pose = poses[idx] if (poses is not None and idx < len(poses)) else None
            yield KITTIFrame(
                sequence=seq,
                frame_idx=idx,
                points=points,
                pose=pose,
            )

    def iter_consecutive_pairs(
        self, seq: int
    ) -> Iterator[tuple[KITTIFrame, KITTIFrame]]:
        """
        Yield (source, target) consecutive frame pairs for ICP evaluation.
        Ground truth relative transform = poses[i+1] @ inv(poses[i]).
        """
        frames = list(self.iter_sequence(seq))
        for i in range(len(frames) - 1):
            yield frames[i], frames[i + 1]

    def iter_all_sequences(
        self, split: str = "train"
    ) -> Iterator[tuple[int, KITTIFrame]]:
        """
        Iterate all sequences for a given split.

        Args:
            split: "train" (seq 00-06), "eval" (seq 07-10), or "all"

        Yields:
            (sequence_id, frame)
        """
        if split == "train":
            seqs = TRAINING_SEQUENCES
        elif split == "eval":
            seqs = EVALUATION_SEQUENCES
        else:
            seqs = TRAINING_SEQUENCES + EVALUATION_SEQUENCES

        for seq in seqs:
            if seq not in self.sequences:
                continue
            try:
                for frame in self.iter_sequence(seq):
                    yield seq, frame
            except FileNotFoundError:
                logger.warning("Sequence %02d not found, skipping", seq)

    @staticmethod
    def relative_transform(
        pose_src: np.ndarray, pose_tgt: np.ndarray
    ) -> np.ndarray:
        """
        Compute ground truth relative transform: T_rel = pose_tgt @ inv(pose_src)

        Args:
            pose_src: (4, 4) world pose of source frame
            pose_tgt: (4, 4) world pose of target frame

        Returns:
            (4, 4) relative transform from source to target coordinate frame
        """
        return pose_tgt @ np.linalg.inv(pose_src)
