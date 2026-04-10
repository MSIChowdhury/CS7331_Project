"""
nsight_parser.py — Nsight Compute CSV Parser
=============================================
Parses Nsight Compute profiling CSV outputs to extract:
  - Arithmetic intensity (FLOPS/byte)
  - Achieved throughput (GFLOPS)
  - Memory bandwidth utilization
  - Occupancy
  - DSMEM utilization

These values feed the roofline.py plot.

Usage inside Docker:
    # Profile with Nsight Compute:
    ncu --csv --metrics \
        gpu__flops_sp_special_add,\
        gpu__flops_sp_special_mul,\
        dram__bytes.sum,\
        sm__throughput.avg_pct_of_peak_sustained_elapsed \
        python benchmark.py > nsight_output.csv

    # Parse:
    python nsight_parser.py --input nsight_output.csv --output results/csvs/nsight_parsed.csv
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ── Nsight Compute metric names we care about ─────────────────
# These may vary slightly between Nsight versions — verify on your installation
METRICS_OF_INTEREST = {
    # FP operations
    "gpu__flops_sp_add":     "flops_sp_add",
    "gpu__flops_sp_mul":     "flops_sp_mul",
    "gpu__flops_sp_fma":     "flops_sp_fma",
    "gpu__flops_hp_add":     "flops_hp_add",
    "gpu__flops_hp_mul":     "flops_hp_mul",
    "gpu__flops_hp_fma":     "flops_hp_fma",
    # Memory
    "dram__bytes.sum":                "dram_bytes",
    "l2__read_hit_rate.pct":          "l2_hit_rate_pct",
    # Timing
    "gpu__time_duration.sum":         "kernel_time_ns",
    # Occupancy
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
    # SM throughput
    "sm__throughput.avg_pct_of_peak_sustained_elapsed":  "sm_throughput_pct",
    # DSMEM
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum": "shared_mem_conflicts",
}


@dataclass
class KernelProfile:
    """Parsed profile for one kernel launch."""
    kernel_name: str
    total_flops: float          # total floating point operations
    dram_bytes: float           # total DRAM bytes transferred
    kernel_time_ns: float       # execution time (nanoseconds)
    arithmetic_intensity: float  # FLOPS/byte
    achieved_gflops: float
    occupancy_pct: float
    l2_hit_rate_pct: float
    sm_throughput_pct: float
    shared_mem_conflicts: int


class NsightParser:
    """
    Parses Nsight Compute --csv output into KernelProfile objects.
    """

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path)

    def parse(self) -> list[KernelProfile]:
        """
        Parse the Nsight CSV and return one KernelProfile per kernel launch.
        """
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Nsight CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path, skiprows=4)  # skip Nsight header lines
        profiles = []

        # Group by kernel name (each kernel may appear multiple times if profiled N-runs)
        if "Kernel Name" not in df.columns:
            logger.error("CSV missing 'Kernel Name' column — is this a valid Nsight output?")
            return []

        for kernel_name, group in df.groupby("Kernel Name"):
            try:
                profile = self._parse_group(kernel_name, group)
                profiles.append(profile)
            except Exception as e:
                logger.warning("Could not parse kernel '%s': %s", kernel_name, e)

        logger.info("Parsed %d kernel profiles from %s", len(profiles), self.csv_path)
        return profiles

    def _parse_group(self, kernel_name: str, group: pd.DataFrame) -> KernelProfile:
        """Extract metrics for one kernel from Nsight rows."""
        def get_metric(metric_key: str, default: float = 0.0) -> float:
            col_name = METRICS_OF_INTEREST.get(metric_key, metric_key)
            if col_name in group.columns:
                vals = pd.to_numeric(group[col_name], errors="coerce").dropna()
                return float(vals.mean()) if len(vals) > 0 else default
            return default

        # FP16 FLOPs = 2 × FMA count (each FMA = 1 add + 1 mul)
        flops_hp_fma = get_metric("gpu__flops_hp_fma")
        flops_sp_fma = get_metric("gpu__flops_sp_fma")
        total_flops  = 2.0 * (flops_hp_fma + flops_sp_fma)   # approximate

        dram_bytes   = get_metric("dram__bytes.sum")
        time_ns      = get_metric("gpu__time_duration.sum")

        ai = total_flops / (dram_bytes + 1e-9)
        achieved_gflops = (total_flops / (time_ns * 1e-9)) / 1e9 if time_ns > 0 else 0.0

        return KernelProfile(
            kernel_name=str(kernel_name),
            total_flops=total_flops,
            dram_bytes=dram_bytes,
            kernel_time_ns=time_ns,
            arithmetic_intensity=ai,
            achieved_gflops=achieved_gflops,
            occupancy_pct=get_metric("sm__warps_active.avg.pct_of_peak_sustained_active"),
            l2_hit_rate_pct=get_metric("l2__read_hit_rate.pct"),
            sm_throughput_pct=get_metric("sm__throughput.avg_pct_of_peak_sustained_elapsed"),
            shared_mem_conflicts=int(get_metric("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum")),
        )

    def to_csv(self, output_path: Path) -> None:
        """Save parsed profiles to a clean CSV."""
        profiles = self.parse()
        import dataclasses
        rows = [dataclasses.asdict(p) for p in profiles]
        if not rows:
            logger.warning("No profiles to save")
            return
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        logger.info("Saved parsed profiles to %s", output_path)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Parse Nsight Compute CSV output")
    parser.add_argument("--input",      type=Path, required=True)
    parser.add_argument("--output",     type=Path, default=Path("results/csvs/nsight_parsed.csv"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    NsightParser(args.input).to_csv(args.output)


if __name__ == "__main__":
    main()
