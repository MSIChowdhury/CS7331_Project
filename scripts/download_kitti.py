#!/usr/bin/env python3
"""KITTI download helper.

KITTI requires accepting the dataset terms on the official site. This helper
records the expected target layout and refuses to fabricate credentials or URLs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare KITTI Odometry download instructions.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/kitti"))
    parser.add_argument("--sequences", nargs="+", default=[f"{i:02d}" for i in range(11)])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("KITTI Odometry must be downloaded from the official KITTI site.")
    logger.info("Requested sequences: %s", " ".join(args.sequences))
    logger.info("Place Velodyne scans under %s/sequences/<seq>/velodyne", args.output_dir)
    logger.info("Place poses under %s/poses/<seq>.txt", args.output_dir)
    logger.info("Mount with: -v %s:/data/kitti:ro", args.output_dir.resolve())


if __name__ == "__main__":
    main()
