"""
pareto.py — Pareto Frontier Computation and Plotting
=====================================================
Computes the latency-energy Pareto frontier from benchmark results
and generates publication-quality figures.

Phase C: sweep α_w ∈ [0.0, 1.0] → one Pareto point per weight.
Phase D: add baseline points to the same plot for comparison.

Output figure: results/figures/pareto_frontier.pdf + .png
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Docker
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

logger = logging.getLogger(__name__)

FIGURE_DPI   = 300
FIGURE_WIDTH = 7.0   # inches (IEEE double-column)
FIGURE_HEIGHT = 4.5


def is_pareto_efficient(costs: np.ndarray) -> np.ndarray:
    """
    Compute Pareto efficiency mask for a set of cost vectors.

    Args:
        costs: (N, 2) array — [latency, energy] per solution (lower is better)

    Returns:
        bool mask of shape (N,) — True if solution is Pareto-efficient
    """
    is_efficient = np.ones(len(costs), dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            # Dominated by any other point if that point is <= in all dims and < in at least one
            dominated = np.all(costs[is_efficient] <= c, axis=1) & \
                        np.any(costs[is_efficient] < c, axis=1)
            dominated[np.where(is_efficient)[0].tolist().index(i)] = False
            is_efficient[np.where(is_efficient)[0][dominated]] = False
    return is_efficient


def compute_pareto_frontier(
    df: pd.DataFrame,
    latency_col: str = "latency_ms",
    energy_col: str  = "energy_mj",
) -> pd.DataFrame:
    """
    Filter a DataFrame to only Pareto-efficient rows.
    Assumes lower latency AND lower energy is better.
    """
    costs = df[[latency_col, energy_col]].values
    mask  = is_pareto_efficient(costs)
    pareto = df[mask].sort_values(latency_col)
    logger.info("Pareto frontier: %d / %d points", mask.sum(), len(df))
    return pareto


def plot_pareto(
    bandit_results:   pd.DataFrame,
    baseline_pcl:     Optional[pd.DataFrame] = None,
    baseline_optuna:  Optional[pd.DataFrame] = None,
    baseline_vanicp:  Optional[pd.DataFrame] = None,
    output_dir:       Path = Path("results/figures"),
    title:            str  = "PCR-Bandit: Latency-Energy Pareto Frontier",
) -> None:
    """
    Generate Pareto frontier plot comparing PCR-Bandit vs. baselines.

    Each baseline is plotted as a single point (fixed config = one operating point).
    PCR-Bandit is plotted as a curve (adaptive = multiple operating points via α_w sweep).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    # ── PCR-Bandit Pareto curve ───────────────────────────────
    if len(bandit_results) > 0:
        pareto = compute_pareto_frontier(bandit_results)
        ax.plot(
            pareto["latency_ms"], pareto["energy_mj"],
            "o-", color="#1f77b4", linewidth=2.0, markersize=6,
            label="PCR-Bandit (Ours)", zorder=5
        )
        ax.fill_between(
            pareto["latency_ms"], pareto["energy_mj"],
            alpha=0.1, color="#1f77b4"
        )

    # ── Baselines (single points) ─────────────────────────────
    baseline_styles = {
        "PCL CPU ICP":     ("s", "#d62728", baseline_pcl),
        "Static Optuna":   ("^", "#2ca02c", baseline_optuna),
        "VAN-ICP":         ("D", "#ff7f0e", baseline_vanicp),
    }
    for label, (marker, color, df) in baseline_styles.items():
        if df is not None and len(df) > 0:
            lat = df["latency_ms"].median()
            eng = df["energy_mj"].median()
            ax.scatter(lat, eng, marker=marker, color=color, s=100,
                       label=label, zorder=6, edgecolors="black", linewidths=0.5)

    # ── Formatting ────────────────────────────────────────────
    ax.set_xlabel("Latency (ms)", fontsize=11)
    ax.set_ylabel("Energy (mJ)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # Note about energy measurement
    ax.text(
        0.01, 0.02,
        "Energy measured on LEAP2 A100 (reliable NVML, ~1ms resolution)",
        transform=ax.transAxes, fontsize=7, color="gray", ha="left"
    )

    plt.tight_layout()

    for ext in ["pdf", "png"]:
        out_path = output_dir / f"pareto_frontier.{ext}"
        fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved: %s", out_path)

    plt.close(fig)
