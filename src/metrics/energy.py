"""Separate N=200 NVML energy windows and package-only AMD RAPL counters."""
from pathlib import Path
import threading
import time
import numpy as np
import pynvml
import torch


def counter_delta(start, end, maximum=None):
    if end >= start:
        return end - start
    if maximum is None or not 0 <= start < maximum or not 0 <= end < maximum:
        raise ValueError("Energy counter reset/wrap cannot be resolved")
    return maximum - start + end


class EnergyMeter:
    def __init__(self, rapl_root=Path("/host-powercap"), samples=200, interval=.01):
        if samples != 200 or interval <= 0:
            raise ValueError("Study energy requires N=200 samples and a positive interval")
        self.samples, self.interval = samples, interval
        roots = [Path(rapl_root)]
        paths = [p for r in roots for p in r.glob("**/energy_uj")
                 if (p.parent / "name").exists()
                 and (p.parent / "name").read_text().strip().startswith("package")]
        if len(paths) != 1:
            raise RuntimeError("Exactly one mounted AMD package RAPL energy counter is required")
        self.rapl = paths[0]
        self.maximum = int((self.rapl.parent / "max_energy_range_uj").read_text())
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        # Refuse silently replacing the energy counter with coarse per-frame power.
        pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        self.idle = self._idle()
        self.raw_windows = []

    def _read(self):
        return (time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.,
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle), int(self.rapl.read_text()))

    def _idle(self):
        torch.cuda.synchronize()
        before = self._read()
        values = []
        for _ in range(self.samples):
            values.append(self._read())
            time.sleep(self.interval)
        after = self._read()
        duration = after[0] - before[0]
        return {"samples": self.samples, "duration_seconds": duration,
                "gpu_power_w": counter_delta(before[2], after[2]) / 1000 / duration,
                "gpu_polled_mean_power_w": float(np.mean([v[1] for v in values])),
                "cpu_package_power_w": counter_delta(before[3], after[3], self.maximum) / 1e6 / duration,
                "raw_samples": values}

    def measure(self, function, deadline):
        done = threading.Event()
        active_samples, errors = [], []
        def poll():
            try:
                for _ in range(self.samples):
                    active_samples.append(self._read())
                    time.sleep(self.interval)
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()
        torch.cuda.synchronize()
        start = self._read()
        worker = threading.Thread(target=poll)
        worker.start()
        iterations = 0
        try:
            while not done.is_set():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Energy window exceeded the four-hour run boundary")
                function(); torch.cuda.synchronize(); iterations += 1
        finally:
            worker.join(timeout=self.samples * self.interval + 5)
        if worker.is_alive() or errors or iterations == 0 or len(active_samples) != self.samples:
            raise RuntimeError("Incomplete energy sampling window: " + str(errors))
        stop = self._read()
        duration = stop[0] - start[0]
        gross_gpu_mj = counter_delta(start[2], stop[2])
        gross_cpu_mj = counter_delta(start[3], stop[3], self.maximum) / 1000
        result = {"samples": self.samples, "iterations": iterations, "duration_seconds": duration,
                  "gpu_gross_mj_per_iteration": gross_gpu_mj / iterations,
                  "gpu_idle_subtracted_mj_per_iteration": (gross_gpu_mj - self.idle["gpu_power_w"] * duration * 1000) / iterations,
                  "cpu_package_gross_mj_per_iteration": gross_cpu_mj / iterations,
                  "cpu_package_idle_subtracted_mj_per_iteration": (gross_cpu_mj - self.idle["cpu_package_power_w"] * duration * 1000) / iterations,
                  "rapl_path": str(self.rapl), "idle": self.idle,
                  "method": "Separate repeated inference window, NVML cumulative energy plus 200 timestamped power samples; signed idle subtraction"}
        # Keep signed values; negative noise is evidence, not a zero-energy result.
        self.raw_windows.append({"start": start, "stop": stop, "active_samples": active_samples, "summary": result})
        return result

    def close(self):
        pynvml.nvmlShutdown()
