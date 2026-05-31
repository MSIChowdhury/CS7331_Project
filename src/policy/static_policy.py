"""Static best-configuration baseline loaded from the Phase B Optuna result."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class StaticPolicy:
    config_id: int = 0

    @classmethod
    def from_json(cls, path: Path, default_config_id: int = 0) -> "StaticPolicy":
        if not Path(path).exists():
            return cls(config_id=default_config_id)
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(config_id=int(raw.get("config_id", default_config_id)))

    def select(self, _context: np.ndarray | None = None) -> int:
        return self.config_id

    def update(self, *_args, **_kwargs) -> None:
        return None
