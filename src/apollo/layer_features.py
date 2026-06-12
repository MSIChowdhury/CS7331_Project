"""Layer feature extraction and vectorization."""

from __future__ import annotations

import math

from src.common import LayerFeatures
from src.networks.common import LayerInfo

LAYER_TYPE_ORDER = [
    "conv2d",
    "depthwise",
    "pointwise",
    "se_fc",
    "head_cls",
    "head_reg",
    "neck_fusion",
    "attention",
    "gd_gather",
    "gd_dist",
]


def onehot_layer_type(layer_type: str) -> list[float]:
    return [1.0 if value == layer_type else 0.0 for value in LAYER_TYPE_ORDER]


def features_from_layer_info(layer: LayerInfo, target_precision: str = "fp16") -> LayerFeatures:
    precision_index = {"fp16": 0, "fp8": 1, "fp4": 2}.get(target_precision, 0)
    return LayerFeatures(
        layer_name=layer.name,
        layer_type_onehot=onehot_layer_type(layer.layer_type),
        depth_normalized=layer.depth_normalized,
        target_precision=precision_index,
    )


def features_to_vector(features: LayerFeatures, feature_dim: int = 32) -> list[float]:
    return features.to_vector(feature_dim=feature_dim)


def log_feature(value: float, base: float = 10.0) -> float:
    if value <= 0:
        return 0.0
    return math.log(value, base)
