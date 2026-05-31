"""Frozen CLIP visual context scaffold for the exploratory RQ4 study."""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VisualEmbeddingConfig:
    model_name: str = "openai/clip-vit-base-patch32"
    projection_dim: int = 16


class VisualContextExtractor:
    """Lazy CLIP wrapper so course-scope code does not require model downloads."""

    def __init__(self, config: VisualEmbeddingConfig | None = None) -> None:
        self.config = config or VisualEmbeddingConfig()
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor

        self._processor = CLIPProcessor.from_pretrained(self.config.model_name)
        self._model = CLIPModel.from_pretrained(self.config.model_name)
        self._model.eval()

    def extract(self, image) -> np.ndarray:
        self._load()
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        vec = features[0].cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(vec) + 1.0e-6
        return vec[: self.config.projection_dim] / norm


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ4 visual-context scaffold.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/csvs"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "visual_context_scaffold.csv"
    row = {
        "method": "clip_visual_context",
        "dataset": "kitti",
        "sequence": -1,
        "n_points": 0,
        "config_id": -1,
        "status": "scaffold_ready",
    }
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    logger.info("We observe the RQ4 scaffold status in %s", path)


if __name__ == "__main__":
    main()
