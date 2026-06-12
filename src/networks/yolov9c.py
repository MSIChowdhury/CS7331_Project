"""YOLOv9-C loader and metadata."""

from __future__ import annotations

from pathlib import Path

from src.networks.common import NetworkSpec, load_ultralytics_model

SPEC = NetworkSpec(
    name="yolov9c",
    weights_filename="yolov9-c.pt",
    published_map_50_95=53.0,
    repo_url="https://github.com/WongKinYiu/yolov9",
    key_architecture="GELAN + PGI",
)


def load_model(weights_root: str | Path) -> object:
    return load_ultralytics_model(SPEC.weights_path(weights_root))
