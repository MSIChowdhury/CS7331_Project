"""Objects365 validation path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Objects365Paths:
    root: Path
    images_dirname: str = "val"
    annotations_file: str = "annotations/zhiyuan_objv2_val.json"

    @property
    def images_dir(self) -> Path:
        return self.root / self.images_dirname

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
