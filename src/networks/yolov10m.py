"""YOLOv10-M loader and metadata."""

from __future__ import annotations

from pathlib import Path

from src.networks.common import NetworkSpec, load_ultralytics_model

SPEC = NetworkSpec(
    name="yolov10m",
    weights_filename="yolov10m.pt",
    published_map_50_95=51.1,
    repo_url="https://github.com/THU-MIG/yolov10",
    key_architecture="NMS-free O2O/O2M heads",
)


def load_model(weights_root: str | Path) -> object:
    return load_ultralytics_model(SPEC.weights_path(weights_root))
