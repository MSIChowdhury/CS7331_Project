"""COCO dataset path validation and minival selection."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CocoPaths:
    root: Path
    split: str = "val2017"
    annotations_file: str = "annotations/instances_val2017.json"

    @property
    def images_dir(self) -> Path:
        return self.root / self.split

    @property
    def annotations_path(self) -> Path:
        return self.root / self.annotations_file

    def validate(self) -> list[str]:
        missing: list[str] = []
        if not self.images_dir.exists():
            missing.append(str(self.images_dir))
        if not self.annotations_path.exists():
            missing.append(str(self.annotations_path))
        return missing


def load_image_ids(annotations_path: str | Path) -> list[int]:
    with Path(annotations_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [int(item["id"]) for item in payload.get("images", [])]


def build_minival_image_ids(
    annotations_path: str | Path,
    image_count: int = 200,
    seed: int = 7331,
) -> list[int]:
    image_ids = load_image_ids(annotations_path)
    rng = random.Random(seed)
    if image_count >= len(image_ids):
        return sorted(image_ids)
    return sorted(rng.sample(image_ids, image_count))
