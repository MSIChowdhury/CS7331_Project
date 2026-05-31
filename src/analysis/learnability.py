"""RQ2 learnability analysis scaffold."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def write_scaffold(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "learnability_scaffold.csv"
    row = {
        "method": "linear_classifier",
        "dataset": "kitti",
        "sequence": -1,
        "n_points": 0,
        "config_id": -1,
        "top1_accuracy": "",
        "top3_accuracy": "",
        "random_baseline_accuracy": 1.0 / 108.0,
        "status": "awaiting_oracle_labels",
    }
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write RQ2 learnability scaffold outputs.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_kitti.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/phase_c_landscape"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = write_scaffold(args.output_dir)
    logger.info("Results show RQ2 scaffold status in %s", path)


if __name__ == "__main__":
    main()
