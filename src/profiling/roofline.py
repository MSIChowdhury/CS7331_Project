"""
roofline.py — Roofline Model Generator
=======================================
Generates roofline model plots for the voxel ICP kernel
on both target architectures (RTX 5080 GB203 and A100 GA100).

Peak performance numbers (from spec sheets + Nsight verification):
  RTX 5080 (sm_100 GB203):
    FP16 Tensor Core peak: ~838 TFLOPS (theoretical)
    Memory bandwidth:      ~960 GB/s (GDDR7)
  A100 (sm_80 GA100):
    FP16 Tensor Core peak: 312 TFLOPS
    Memory bandwidth:      2000 GB/s (HBM2e)

Usage: Parse Nsight Compute CSV first via nsight_parser.py,
       then pass arithmetic intensity and achieved GFLOPS here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

FIGURE_DPI    = 300
FIGURE_WIDTH  = 7.0
FIGURE_HEIGHT = 5.0


@dataclass
class HardwareSpec:
    """Peak hardware capabilities for a given GPU."""
    name: str
    peak_fp16_tflops: float    # FP16 Tensor Core peak
    peak_fp32_tflops: float    # FP32 scalar peak
    memory_bw_gbs: float       # Peak memory bandwidth (GB/s)

    @property
    def ridge_point_fp16(self) -> float:
        """Arithmetic intensity at which compute-bound begins (FP16)."""
        return (self.peak_fp16_tflops * 1000) / self.memory_bw_gbs  # FLOPS/byte

    @property
    def ridge_point_fp32(self) -> float:
        return (self.peak_fp32_tflops * 1000) / self.memory_bw_gbs


# Hardware specifications (from datasheets; verify with Nsight)
RTX_5080 = HardwareSpec(
    name="RTX 5080 (GB203, sm_100)",
    peak_fp16_tflops=838.0,   # theoretical; actual ~70% sustained
    peak_fp32_tflops=84.4,
    memory_bw_gbs=960.0,
)

A100_SXM4 = HardwareSpec(
    name="A100 SXM4 (GA100, sm_80)",
    peak_fp16_tflops=312.0,
    peak_fp32_tflops=19.5,
    memory_bw_gbs=2000.0,
)


@dataclass
class KernelPoint:
    """A single kernel measurement point for the roofline plot."""
    label: str
    arithmetic_intensity: float   # FLOPS/byte (from Nsight)
    achieved_gflops: float        # actual GFLOPS achieved
    precision: str                # "FP16", "FP8", "FP4"
    marker: str = "o"
    color: str  = "blue"


def plot_roofline(
    hw: HardwareSpec,
    kernel_points: list[KernelPoint],
    output_dir: Path = Path("results/figures"),
    filename_prefix: str = "roofline",
) -> None:
    """
    Generate roofline model for a given GPU with kernel operating points.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    # ── Roofline curves ───────────────────────────────────────
    ai_range = np.logspace(-1, 4, 1000)  # Arithmetic intensity range

    # FP32 roofline
    fp32_perf = np.minimum(
        hw.peak_fp32_tflops * 1000,  # → GFLOPS
        ai_range * hw.memory_bw_gbs   # bandwidth-bound
    )
    ax.loglog(ai_range, fp32_perf, "k--", linewidth=1.5, label="FP32 peak", alpha=0.7)

    # FP16 roofline
    fp16_perf = np.minimum(
        hw.peak_fp16_tflops * 1000,
        ai_range * hw.memory_bw_gbs
    )
    ax.loglog(ai_range, fp16_perf, "b-", linewidth=2.0, label="FP16 Tensor Core peak")

    # Ridge points
    ax.axvline(hw.ridge_point_fp32, color="black", linestyle=":", alpha=0.5, linewidth=1)
    ax.axvline(hw.ridge_point_fp16, color="blue",  linestyle=":", alpha=0.5, linewidth=1)

    # ── Kernel operating points ───────────────────────────────
    for kp in kernel_points:
        ax.scatter(
            kp.arithmetic_intensity, kp.achieved_gflops,
            marker=kp.marker, color=kp.color, s=120, zorder=5,
            label=f"{kp.label} ({kp.precision})",
            edgecolors="black", linewidths=0.5
        )
        # Efficiency annotation
        ai = kp.arithmetic_intensity
        bound = min(hw.peak_fp16_tflops * 1000, ai * hw.memory_bw_gbs)
        efficiency_pct = 100.0 * kp.achieved_gflops / bound if bound > 0 else 0
        ax.annotate(
            f"{efficiency_pct:.0f}%",
            xy=(ai, kp.achieved_gflops),
            xytext=(ai * 1.15, kp.achieved_gflops * 1.1),
            fontsize=8
        )

    # ── Formatting ────────────────────────────────────────────
    ax.set_xlabel("Arithmetic Intensity (FLOPS/byte)", fontsize=11)
    ax.set_ylabel("Performance (GFLOPS)", fontsize=11)
    ax.set_title(f"Roofline Model — {hw.name}", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, which="both", alpha=0.3, linestyle="--")

    plt.tight_layout()

    name_slug = hw.name.split("(")[0].strip().lower().replace(" ", "_")
    for ext in ["pdf", "png"]:
        out_path = output_dir / f"{filename_prefix}_{name_slug}.{ext}"
        fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved: %s", out_path)

    plt.close(fig)
