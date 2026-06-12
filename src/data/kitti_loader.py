"""KITTI object-detection path helpers.

This module intentionally targets KITTI object detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class KittiDetectionPaths:
    root: Path
    split: str = "training"

    @property
    def images_dir(self) -> Path:
        return self.root / self.split / "image_2"

    @property
    def labels_dir(self) -> Path:
        return self.root / self.split / "label_2"

    @property
    def calibration_dir(self) -> Path:
        return self.root / self.split / "calib"

    def validate(self) -> list[str]:
        missing: list[str] = []
        for path in (self.images_dir, self.labels_dir, self.calibration_dir):
            if not path.exists():
                missing.append(str(path))
        return missing
