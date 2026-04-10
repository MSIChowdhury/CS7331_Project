"""
nvml_logger.py — GPU Energy Logging via NVML (pynvml)
=====================================================
Measures per-kernel energy consumption using NVML.

IMPORTANT: Only reliable on LEAP2 A100 (NVML sampling ~1ms).
On RTX 5080 (consumer GPU), NVML sampling ~10ms but ICP kernel
runs ~2ms → energy signal is dominated by noise.

Usage:
    with NVMLEnergyLogger(device_idx=0) as logger:
        # measure idle baseline for 5 seconds
        baseline_mw = logger.measure_idle_power(duration_s=5.0)
        # run kernel
        with logger.measure_kernel() as m:
            run_cuda_kernel()
        energy_mj = m.energy_mj
        net_energy_mj = m.energy_mj - baseline_mw * m.duration_ms / 1000.0
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False

logger = logging.getLogger(__name__)

# NVML sampling resolution (consumer RTX vs. datacenter)
NVML_SAMPLE_MS_CONSUMER   = 10.0   # RTX 5080 — unreliable for short kernels
NVML_SAMPLE_MS_DATACENTER = 1.0    # A100 — reliable


@dataclass
class EnergyMeasurement:
    """Result of a single energy measurement window."""
    energy_mj: float           # total energy consumed (millijoules)
    duration_ms: float         # wall-clock duration of measurement
    power_samples: list[float] = field(default_factory=list)  # (mW) if sampled
    baseline_mw: float = 0.0   # idle power (mW), set by caller
    net_energy_mj: float = 0.0  # energy above idle


class NVMLEnergyLogger:
    """
    Context-manager energy logger using NVML.

    Preferred usage: use as a context manager for the NVML session,
    then call measure_kernel() as a nested context for each kernel.
    """

    def __init__(
        self,
        device_idx: int = 0,
        warn_if_consumer: bool = True,
    ) -> None:
        self.device_idx = device_idx
        self._handle = None
        self._initialized = False
        self.warn_if_consumer = warn_if_consumer
        self._is_datacenter: Optional[bool] = None

    def __enter__(self) -> "NVMLEnergyLogger":
        self._init()
        return self

    def __exit__(self, *_) -> None:
        self._shutdown()

    def _init(self) -> None:
        if not NVML_AVAILABLE:
            logger.warning("pynvml not available — energy logging disabled")
            return
        if not self._initialized:
            pynvml.nvmlInit()
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_idx)
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode()
            self._is_datacenter = "A100" in name or "A10" in name or "V100" in name or "H100" in name
            if self.warn_if_consumer and not self._is_datacenter:
                logger.warning(
                    "Device '%s' appears to be a consumer GPU. "
                    "NVML energy sampling (~10ms) is unreliable for short kernels (~2ms). "
                    "Do NOT report energy from this device in the paper. "
                    "Use LEAP2 A100 for energy-aware training.",
                    name,
                )
            logger.info("NVML initialized: device=%d (%s), datacenter=%s",
                        self.device_idx, name, self._is_datacenter)

    def _shutdown(self) -> None:
        if self._initialized and NVML_AVAILABLE:
            pynvml.nvmlShutdown()
            self._initialized = False
            self._handle = None

    def get_power_mw(self) -> float:
        """Instantaneous power in milliwatts (NVML returns milliwatts)."""
        if not self._initialized or not NVML_AVAILABLE:
            return 0.0
        return float(pynvml.nvmlDeviceGetPowerUsage(self._handle))

    def get_total_energy_mj(self) -> float:
        """
        Total energy consumed since last driver reset (millijoules).
        Preferred over power sampling on A100 (monotonic counter, ~1ms resolution).
        """
        if not self._initialized or not NVML_AVAILABLE:
            return 0.0
        try:
            return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except pynvml.NVMLError:
            return 0.0

    def measure_idle_power(self, duration_s: float = 5.0, n_samples: int = 50) -> float:
        """
        Measure mean idle (baseline) power over a quiet period.
        Call BEFORE submitting any GPU work.

        Returns:
            mean idle power in milliwatts
        """
        if not self._initialized:
            return 0.0
        samples = []
        interval = duration_s / n_samples
        for _ in range(n_samples):
            samples.append(self.get_power_mw())
            time.sleep(interval)
        baseline = float(sum(samples) / len(samples))
        logger.info("Idle baseline power: %.1f mW (%.1f W) over %.1fs", baseline, baseline/1000, duration_s)
        return baseline

    @contextlib.contextmanager
    def measure_kernel(self, baseline_mw: float = 0.0):
        """
        Context manager: measure energy consumed during a code block.

        Preferred method (monotonic NVML counter):
            energy = E_counter_after - E_counter_before

        Args:
            baseline_mw: idle power (mW) to subtract for net energy

        Yields:
            EnergyMeasurement (populated after context exits)
        """
        m = EnergyMeasurement(energy_mj=0.0, duration_ms=0.0, baseline_mw=baseline_mw)

        if not self._initialized or not NVML_AVAILABLE:
            yield m
            return

        energy_before = self.get_total_energy_mj()
        t0 = time.perf_counter()

        yield m  # caller runs kernel here

        t1 = time.perf_counter()
        energy_after = self.get_total_energy_mj()

        m.duration_ms = (t1 - t0) * 1000.0
        m.energy_mj   = energy_after - energy_before

        # Net energy (above idle)
        idle_contribution = baseline_mw * m.duration_ms / 1000.0  # mW * ms / 1000 = mJ
        m.net_energy_mj = max(m.energy_mj - idle_contribution, 0.0)

        logger.debug(
            "Kernel energy: %.2f mJ gross, %.2f mJ net, %.2f ms",
            m.energy_mj, m.net_energy_mj, m.duration_ms
        )
