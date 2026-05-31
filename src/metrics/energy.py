"""Software-accessible energy metrics for the study."""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import pynvml

    NVML_AVAILABLE = True
except ImportError:
    pynvml = None
    NVML_AVAILABLE = False


@dataclass
class EnergyWindow:
    gross_energy_mj: float = 0.0
    idle_subtracted_energy_mj: float = 0.0
    duration_ms: float = 0.0
    baseline_power_mw: float = 0.0
    available: bool = False


class NVMLEnergyMeter:
    """NVML monotonic energy counter with idle subtraction."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._handle = None
        self._initialized = False

    def __enter__(self) -> "NVMLEnergyMeter":
        if not NVML_AVAILABLE:
            logger.warning("pynvml is unavailable; GPU energy metrics are disabled")
            return self
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._initialized = True
        return self

    def __exit__(self, *_args) -> None:
        if self._initialized and NVML_AVAILABLE:
            pynvml.nvmlShutdown()
        self._initialized = False
        self._handle = None

    def total_energy_mj(self) -> float:
        if not self._initialized or self._handle is None:
            return 0.0
        try:
            return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except pynvml.NVMLError:
            return 0.0

    def power_mw(self) -> float:
        if not self._initialized or self._handle is None:
            return 0.0
        return float(pynvml.nvmlDeviceGetPowerUsage(self._handle))

    def idle_baseline_mw(self, duration_s: float = 5.0, samples: int = 50) -> float:
        if not self._initialized:
            return 0.0
        interval = duration_s / max(samples, 1)
        values = []
        for _ in range(samples):
            values.append(self.power_mw())
            time.sleep(interval)
        baseline = float(sum(values) / len(values)) if values else 0.0
        logger.info("We observe idle GPU baseline %.1f mW", baseline)
        return baseline

    @contextlib.contextmanager
    def measure(self, baseline_power_mw: float = 0.0):
        window = EnergyWindow(baseline_power_mw=baseline_power_mw, available=self._initialized)
        if not self._initialized:
            yield window
            return

        start_energy = self.total_energy_mj()
        start_time = time.perf_counter()
        yield window
        end_time = time.perf_counter()
        end_energy = self.total_energy_mj()

        window.duration_ms = (end_time - start_time) * 1000.0
        window.gross_energy_mj = max(end_energy - start_energy, 0.0)
        idle_mj = baseline_power_mw * window.duration_ms / 1000.0
        window.idle_subtracted_energy_mj = max(window.gross_energy_mj - idle_mj, 0.0)


def find_rapl_energy_paths(root: Path = Path("/sys/class/powercap")) -> list[Path]:
    if not root.exists():
        return []
    paths = list(root.rglob("energy_uj")) + list(root.rglob("energy_pkg"))
    return sorted(path for path in paths if path.is_file())


def read_rapl_uj(path: Path) -> int:
    return int(Path(path).read_text(encoding="utf-8").strip())
