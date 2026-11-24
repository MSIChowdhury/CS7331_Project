"""GPU condition log for timing sessions (reviewer revision 2026-11-24): one NVML sample per second of graphics/SM/memory
clock, temperature, power, performance state, clock-event (throttle) reasons and the number of compute processes on the
GPU, written to CSV. `others()` lets a timing loop refuse to measure while another process uses the GPU."""
import csv
import threading
import time
import pynvml

FIELDS = ["t_s", "graphics_mhz", "sm_mhz", "mem_mhz", "temp_c", "power_w", "pstate", "clock_event_reasons",
          "compute_processes"]


def _reasons(handle):
    for name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        if hasattr(pynvml, name):
            return int(getattr(pynvml, name)(handle))
    return -1


class GpuMonitor:
    def __init__(self, path, period_s=1.0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.path, self.period, self.stop_event = path, period_s, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        h = self.handle
        clock = lambda kind: pynvml.nvmlDeviceGetClockInfo(h, kind)
        return {"graphics_mhz": clock(pynvml.NVML_CLOCK_GRAPHICS), "sm_mhz": clock(pynvml.NVML_CLOCK_SM),
                "mem_mhz": clock(pynvml.NVML_CLOCK_MEM),
                "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                "power_w": pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0, "pstate": pynvml.nvmlDeviceGetPerformanceState(h),
                "clock_event_reasons": _reasons(h), "compute_processes": self.processes()}

    def processes(self):
        return len(pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle))

    def others(self):
        """Compute processes on the GPU besides this one."""
        return max(0, self.processes() - 1)

    def _run(self):
        start = time.monotonic()
        with open(self.path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            while not self.stop_event.is_set():
                writer.writerow({"t_s": round(time.monotonic() - start, 3), **self.sample()})
                stream.flush()
                self.stop_event.wait(self.period)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join()
