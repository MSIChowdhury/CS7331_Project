#!/usr/bin/env python3
"""3DMatch download helper for post-course indoor-domain checks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 3DMatch dataset instructions.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/3dmatch"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Download 3DMatch from https://3dmatch.cs.princeton.edu/")
    logger.info("Extract fragments under %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
