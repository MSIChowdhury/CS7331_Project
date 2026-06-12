"""YOLOv11-M loader and metadata."""

from __future__ import annotations

from pathlib import Path

from src.networks.common import NetworkSpec, load_ultralytics_model

SPEC = NetworkSpec(
    name="yolov11m",
    weights_filename="yolo11m.pt",
    published_map_50_95=51.5,
    repo_url="https://github.com/ultralytics/ultralytics",
    key_architecture="C3K2 + PSA neck",
)


def load_model(weights_root: str | Path) -> object:
    return load_ultralytics_model(SPEC.weights_path(weights_root))
