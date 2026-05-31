"""Enumerate the 108 Blackwell kernel configurations used by the study."""

from __future__ import annotations

import argparse
import csv
import itertools
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelConfig:
    config_id: int
    cluster_size: int
    thread_block: int
    precision: str
    tile_size: int

    @property
    def precision_id(self) -> int:
        return {"fp16": 0, "fp8": 1, "fp4": 2}[self.precision]

    def validate(self) -> None:
        if self.cluster_size not in {1, 2, 4, 8}:
            raise ValueError(f"cluster_size must be one of 1,2,4,8: {self.cluster_size}")
        if self.thread_block not in {128, 256, 512}:
            raise ValueError(f"thread_block must be one of 128,256,512: {self.thread_block}")
        if self.precision not in {"fp16", "fp8", "fp4"}:
            raise ValueError(f"precision must be fp16, fp8, or fp4: {self.precision}")
        if self.tile_size not in {16, 32, 64}:
            raise ValueError(f"tile_size must be one of 16,32,64: {self.tile_size}")
        if self.cluster_size > 8:
            raise ValueError("cluster_size exceeds the portable GB203 limit")


class SearchSpace:
    """Flat action list for Optuna, oracle labeling, and online policies."""

    def __init__(self, config_path: Path = Path("configs/search_space.yaml")) -> None:
        self.config_path = Path(config_path)
        self.actions = self._load_actions(self.config_path)
        self.n_actions = len(self.actions)
        if self.n_actions != 108:
            raise ValueError(f"Expected 108 configurations, observed {self.n_actions}")
        logger.info("We observe %d kernel configurations in %s", self.n_actions, self.config_path)

    @staticmethod
    def _values(raw: dict, name: str) -> list:
        try:
            return list(raw["parameters"][name]["values"])
        except KeyError as exc:
            raise KeyError(f"Missing search-space parameter: {name}") from exc

    @classmethod
    def _load_actions(cls, path: Path) -> list[KernelConfig]:
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        actions: list[KernelConfig] = []
        for idx, (cluster_size, thread_block, precision, tile_size) in enumerate(
            itertools.product(
                cls._values(raw, "cluster_size"),
                cls._values(raw, "thread_block"),
                cls._values(raw, "precision"),
                cls._values(raw, "tile_size"),
            )
        ):
            cfg = KernelConfig(
                config_id=idx,
                cluster_size=int(cluster_size),
                thread_block=int(thread_block),
                precision=str(precision).lower(),
                tile_size=int(tile_size),
            )
            cfg.validate()
            actions.append(cfg)
        return actions

    def action_at(self, index: int) -> KernelConfig:
        return self.actions[index]

    def to_rows(self) -> list[dict]:
        return [asdict(action) | {"precision_id": action.precision_id} for action in self.actions]

    def write_csv(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "search_space_108_configs.csv"
        rows = self.to_rows()
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Results show the 108-config action space in %s", path)
        return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Enumerate the Blackwell kernel search space.")
    parser.add_argument("--config", type=Path, default=Path("configs/search_space.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/csvs"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    SearchSpace(args.config).write_csv(args.output_dir)


if __name__ == "__main__":
    main()
