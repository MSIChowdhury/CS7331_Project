"""Common network loading and layer registry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    name: str
    weights_filename: str
    published_map_50_95: float
    repo_url: str
    key_architecture: str

    def weights_path(self, weights_root: str | Path) -> Path:
        return Path(weights_root) / self.weights_filename


@dataclass(frozen=True, slots=True)
class LayerInfo:
    name: str
    layer_type: str
    depth_index: int
    total_layers: int

    @property
    def depth_normalized(self) -> float:
        if self.total_layers <= 1:
            return 0.0
        return self.depth_index / (self.total_layers - 1)


def classify_layer(name: str, module: object) -> str:
    lowered = name.lower()
    class_name = module.__class__.__name__.lower()
    if "depthwise" in lowered or "dw" in lowered:
        return "depthwise"
    if "head" in lowered or "detect" in lowered:
        return "head"
    if "fusion" in lowered or "concat" in lowered or "neck" in lowered:
        return "neck_fusion"
    if "attention" in lowered or "psa" in lowered:
        return "attention"
    if "gather" in lowered:
        return "gd_gather"
    if "distribute" in lowered or "dist" in lowered:
        return "gd_dist"
    if "conv" in class_name:
        return "conv2d"
    if "linear" in class_name:
        return "se_fc"
    return "other"


def iter_quantizable_layers(model: object) -> Iterator[LayerInfo]:
    if not hasattr(model, "named_modules"):
        return
    modules = [(name, module) for name, module in model.named_modules() if name]
    quantizable = [
        (name, module)
        for name, module in modules
        if any(hasattr(module, attr) for attr in ("weight", "bias"))
    ]
    total = len(quantizable)
    for index, (name, module) in enumerate(quantizable):
        yield LayerInfo(
            name=name,
            layer_type=classify_layer(name, module),
            depth_index=index,
            total_layers=total,
        )


def load_ultralytics_model(weights_path: str | Path) -> object:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is required to load YOLO models") from exc
    return YOLO(str(weights_path))
