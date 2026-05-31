"""Plotting helpers for RQ1-RQ3 figures."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HardwareSpec:
    name: str = "RTX 5080 (GB203, sm_100)"
    memory_bw_gbs: float = 960.0
    fp16_tflops: float = 112.0
    fp8_tflops: float = 224.0
    fp4_tflops: float = 448.0


@dataclass
class RooflinePoint:
    label: str
    arithmetic_intensity: float
    observed_gflops: float
    precision: str


def plot_roofline(points: list[RooflinePoint], output_path: Path, hardware: HardwareSpec | None = None) -> None:
    hw = hardware or HardwareSpec()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai = np.logspace(-2, 4, 1000)
    peaks = {
        "FP16": hw.fp16_tflops * 1000.0,
        "FP8": hw.fp8_tflops * 1000.0,
        "FP4": hw.fp4_tflops * 1000.0,
    }

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for label, peak in peaks.items():
        ax.loglog(ai, np.minimum(peak, ai * hw.memory_bw_gbs), label=f"{label} roofline")

    for point in points:
        ax.scatter(point.arithmetic_intensity, point.observed_gflops, s=70, label=f"{point.label} {point.precision}")

    ax.set_xlabel("Arithmetic intensity (FLOPs/byte)")
    ax.set_ylabel("Observed performance (GFLOP/s)")
    ax.set_title(f"Roofline model: {hw.name}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    logger.info("We observe roofline figure written to %s", output_path)
    plt.close(fig)
