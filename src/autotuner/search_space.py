"""
search_space.py — Kernel Configuration Action Space
====================================================
Defines the discrete action space for the LinUCB bandit.
Each action is a KernelConfig struct specifying all tunable
parameters for the voxel ICP CUDA kernel.

The search space is intentionally kept to ~500-2000 configs
to keep the bandit tractable. A full grid would be ~10K+ —
too large for a bandit (use Optuna for that in Phase B).

Loads from configs/search_space.yaml; provides flat action list.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelConfig:
    """
    A single kernel configuration (action in the bandit's action space).
    All fields must be hashable (frozen dataclass).
    """
    cluster_size: int       # 1, 2, 4, 8 (portable Blackwell cluster)
    block_dim_x: int        # 64, 128, 256 (threads per block, x-dim)
    voxel_tile_log2: int    # 2=4, 3=8, 4=16 (voxel tile size power-of-2)
    precision: int          # 0=FP16, 1=FP8, 2=FP4
    voxel_size_cm: int      # 10=0.1m, 25=0.25m, 50=0.5m (centimeters to avoid float keys)
    max_iters: int          # 20, 50 (ICP iteration limit)

    @property
    def voxel_size(self) -> float:
        return self.voxel_size_cm / 100.0

    @property
    def precision_name(self) -> str:
        return {0: "FP16", 1: "FP8", 2: "FP4"}.get(self.precision, "UNKNOWN")

    def to_dict(self) -> dict:
        return {
            "cluster_size":    self.cluster_size,
            "block_dim_x":     self.block_dim_x,
            "voxel_tile_log2": self.voxel_tile_log2,
            "precision":       self.precision,
            "precision_name":  self.precision_name,
            "voxel_size_m":    self.voxel_size,
            "max_iters":       self.max_iters,
        }


class SearchSpace:
    """
    Defines and manages the discrete action space.

    Default space (all combinations):
      cluster_size:    [1, 2, 4, 8]         → 4 choices
      block_dim_x:     [128, 256]            → 2 choices
      voxel_tile_log2: [2, 3, 4]            → 3 choices
      precision:       [0, 1, 2]            → 3 choices (FP16/FP8/FP4)
      voxel_size_cm:   [10, 25, 50]         → 3 choices
      max_iters:       [20, 50]             → 2 choices
    Total: 4 × 2 × 3 × 3 × 3 × 2 = 432 configs (manageable for LinUCB)
    """

    # Default parameter ranges
    DEFAULT_CLUSTER_SIZES   = [1, 2, 4, 8]
    DEFAULT_BLOCK_DIMS      = [128, 256]
    DEFAULT_VOXEL_TILE_LOG2 = [2, 3, 4]
    DEFAULT_PRECISIONS      = [0, 1, 2]    # FP16, FP8, FP4
    DEFAULT_VOXEL_SIZES_CM  = [10, 25, 50]
    DEFAULT_MAX_ITERS       = [20, 50]

    def __init__(self, yaml_path: Optional[Path] = None) -> None:
        if yaml_path and Path(yaml_path).exists():
            self._load_from_yaml(yaml_path)
        else:
            self.cluster_sizes   = self.DEFAULT_CLUSTER_SIZES
            self.block_dims      = self.DEFAULT_BLOCK_DIMS
            self.voxel_tile_log2 = self.DEFAULT_VOXEL_TILE_LOG2
            self.precisions      = self.DEFAULT_PRECISIONS
            self.voxel_sizes_cm  = self.DEFAULT_VOXEL_SIZES_CM
            self.max_iters       = self.DEFAULT_MAX_ITERS

        self.actions: list[KernelConfig] = self._build_action_list()
        self.n_actions = len(self.actions)
        logger.info("SearchSpace: %d actions", self.n_actions)

    def _load_from_yaml(self, path: Path) -> None:
        with open(path) as f:
            cfg = yaml.safe_load(f)
        p = cfg["parameters"]
        self.cluster_sizes   = p["cluster_size"]["values"]
        self.block_dims      = p["block_dim_x"]["values"]
        self.voxel_tile_log2 = p["voxel_tile_log2"]["values"]
        self.precisions      = p["precision"]["values"]
        self.voxel_sizes_cm  = p["voxel_size_cm"]["values"]
        self.max_iters       = p["max_iters"]["values"]

    def _build_action_list(self) -> list[KernelConfig]:
        configs = []
        for cs, bd, vt, pr, vs, mi in itertools.product(
            self.cluster_sizes,
            self.block_dims,
            self.voxel_tile_log2,
            self.precisions,
            self.voxel_sizes_cm,
            self.max_iters,
        ):
            # Skip invalid combos: cluster_size must divide grid evenly
            # (runtime check; we include all here and filter at launch)
            configs.append(KernelConfig(
                cluster_size=cs,
                block_dim_x=bd,
                voxel_tile_log2=vt,
                precision=pr,
                voxel_size_cm=vs,
                max_iters=mi,
            ))
        return configs

    def action_at(self, idx: int) -> KernelConfig:
        return self.actions[idx]

    def index_of(self, config: KernelConfig) -> int:
        return self.actions.index(config)

    def sample_random(self, rng: Optional[np.random.Generator] = None) -> tuple[int, KernelConfig]:
        """Sample a random action (for warm-up / exploration baseline)."""
        if rng is None:
            rng = np.random.default_rng()
        idx = int(rng.integers(0, self.n_actions))
        return idx, self.actions[idx]

    def summary(self) -> dict:
        return {
            "n_actions":     self.n_actions,
            "cluster_sizes": self.cluster_sizes,
            "block_dims":    self.block_dims,
            "precisions":    ["FP16", "FP8", "FP4"],
            "voxel_sizes_m": [vs / 100.0 for vs in self.voxel_sizes_cm],
            "max_iters":     self.max_iters,
        }
