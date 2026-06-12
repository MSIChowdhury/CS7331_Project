"""Gold-YOLO-L metadata and source-install placeholder."""

from __future__ import annotations

from pathlib import Path

from src.networks.common import NetworkSpec

SPEC = NetworkSpec(
    name="goldyolo_l",
    weights_filename="gold_yolo_l.pth",
    published_map_50_95=51.8,
    repo_url="https://github.com/huawei-noah/Efficient-Computing",
    key_architecture="Gather-and-Distribute feature fusion",
)


def load_model(weights_root: str | Path) -> object:
    weights_path = SPEC.weights_path(weights_root)
    raise RuntimeError(
        "Gold-YOLO-L requires the Huawei Efficient-Computing source checkout. "
        f"Expected weights at {weights_path}."
    )
