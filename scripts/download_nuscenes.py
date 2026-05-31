#!/usr/bin/env python3
"""nuScenes download helper for the post-course cross-sensor study."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare nuScenes dataset instructions.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_nuscenes.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--version", default="v1.0-mini")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Download nuScenes %s from https://www.nuscenes.org/nuscenes", args.version)
    logger.info("Extract the dataset under %s", args.output_dir.resolve())
    logger.info("Mount with: -v %s:/data/nuscenes:ro", args.output_dir.resolve())


if __name__ == "__main__":
    main()
