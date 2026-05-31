"""Disjoint LinUCB policy for geometry-conditioned kernel selection."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.search.search_space import SearchSpace

logger = logging.getLogger(__name__)


@dataclass
class LinUCBConfig:
    alpha: float = 1.0
    context_dim: int = 8
    regularization: float = 1.0e-3
    select_budget_ms: float = 0.1


@dataclass
class LinUCBState:
    a_mats: np.ndarray
    b_vecs: np.ndarray
    counts: np.ndarray
    total_steps: int = 0


class LinUCBPolicy:
    """Disjoint LinUCB over a fixed list of kernel configurations."""

    def __init__(self, config: LinUCBConfig, n_actions: int) -> None:
        self.config = config
        self.n_actions = n_actions
        d = config.context_dim
        reg = config.regularization
        self.state = LinUCBState(
            a_mats=np.stack([reg * np.eye(d, dtype=np.float64) for _ in range(n_actions)]),
            b_vecs=np.zeros((n_actions, d), dtype=np.float64),
            counts=np.zeros(n_actions, dtype=np.int64),
        )
        self._a_inv = np.stack([np.eye(d, dtype=np.float64) / reg for _ in range(n_actions)])
        self._dirty = np.zeros(n_actions, dtype=bool)

    def select(self, context: np.ndarray) -> tuple[int, float]:
        start = time.perf_counter()
        x = self._validate_context(context)
        dirty_indices = np.flatnonzero(self._dirty)
        for action in dirty_indices:
            self._a_inv[action] = np.linalg.inv(self.state.a_mats[action])
            self._dirty[action] = False

        scores = np.empty(self.n_actions, dtype=np.float64)
        for action in range(self.n_actions):
            theta = self._a_inv[action] @ self.state.b_vecs[action]
            exploit = float(theta @ x)
            explore = float(self.config.alpha * np.sqrt(x @ self._a_inv[action] @ x))
            scores[action] = exploit + explore

        selected = int(np.argmax(scores))
        overhead_ms = (time.perf_counter() - start) * 1000.0
        if overhead_ms > self.config.select_budget_ms:
            logger.warning("We observe LinUCB selection overhead %.3f ms", overhead_ms)
        return selected, overhead_ms

    def update(self, action: int, context: np.ndarray, observed_latency_ms: float) -> None:
        x = self._validate_context(context)
        reward = -float(observed_latency_ms)
        self.state.a_mats[action] += np.outer(x, x)
        self.state.b_vecs[action] += reward * x
        self.state.counts[action] += 1
        self.state.total_steps += 1
        self._dirty[action] = True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            a_mats=self.state.a_mats,
            b_vecs=self.state.b_vecs,
            counts=self.state.counts,
            total_steps=np.array([self.state.total_steps]),
        )
        logger.info("We observe policy state saved to %s", path)

    def load(self, path: Path) -> None:
        raw = np.load(path)
        self.state.a_mats = raw["a_mats"]
        self.state.b_vecs = raw["b_vecs"]
        self.state.counts = raw["counts"]
        self.state.total_steps = int(raw["total_steps"][0])
        self._a_inv = np.stack([np.linalg.inv(mat) for mat in self.state.a_mats])
        self._dirty = np.zeros(self.n_actions, dtype=bool)

    def diagnostics(self) -> dict:
        theta = np.stack([self._a_inv[a] @ self.state.b_vecs[a] for a in range(self.n_actions)])
        return {
            "total_steps": self.state.total_steps,
            "n_actions": self.n_actions,
            "max_pulls": int(self.state.counts.max()) if self.n_actions else 0,
            "theta_norm_mean": float(np.linalg.norm(theta, axis=1).mean()) if self.n_actions else 0.0,
        }

    def _validate_context(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)
        expected = (self.config.context_dim,)
        if x.shape != expected:
            raise ValueError(f"context shape must be {expected}, observed {x.shape}")
        return x


def load_config(path: Path) -> LinUCBConfig:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    policy = raw.get("policy", {})
    return LinUCBConfig(
        alpha=float(policy.get("alpha", 1.0)),
        context_dim=int(policy.get("context_dim", 8)),
        regularization=float(policy.get("regularization", 1.0e-3)),
        select_budget_ms=float(policy.get("select_budget_ms", 0.1)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a LinUCB policy smoke test.")
    parser.add_argument("--config", type=Path, default=Path("configs/policy_config.yaml"))
    parser.add_argument("--search-space", type=Path, default=Path("configs/search_space.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/csvs"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    space = SearchSpace(args.search_space)
    policy = LinUCBPolicy(load_config(args.config), n_actions=space.n_actions)
    rng = np.random.default_rng(42)
    rows = []
    for step in range(10):
        context = rng.random(policy.config.context_dim)
        action, overhead_ms = policy.select(context)
        observed_latency_ms = 1.0 + float(action % 17) * 0.1
        policy.update(action, context, observed_latency_ms)
        rows.append(
            {
                "step": step,
                "method": "LinUCB-geo",
                "dataset": "synthetic_smoke",
                "sequence": -1,
                "n_points": 0,
                "config_id": action,
                "observed_latency_ms": observed_latency_ms,
                "policy_overhead_ms": overhead_ms,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "linucb_policy_smoke.csv"
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Results show LinUCB smoke rows in %s", output_path)


if __name__ == "__main__":
    main()
