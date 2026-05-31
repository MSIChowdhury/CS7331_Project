"""nuScenes loader scaffold for post-course cross-sensor checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


@dataclass
class NuScenesSample:
    scene_token: str
    sample_token: str
    lidar_path: Path
    camera_path: Path | None


class NuScenesLoader:
    def __init__(self, root: Path = Path("/data/nuscenes"), version: str = "v1.0-mini") -> None:
        self.root = Path(root)
        self.version = version

    def iter_samples(self) -> Iterator[NuScenesSample]:
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise RuntimeError("nuscenes-devkit must be installed in the Docker image") from exc

        nusc = NuScenes(version=self.version, dataroot=str(self.root), verbose=False)
        for sample in nusc.sample:
            lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            camera_token = sample["data"].get("CAM_FRONT")
            camera = nusc.get("sample_data", camera_token) if camera_token else None
            yield NuScenesSample(
                scene_token=sample["scene_token"],
                sample_token=sample["token"],
                lidar_path=self.root / lidar["filename"],
                camera_path=(self.root / camera["filename"]) if camera else None,
            )
