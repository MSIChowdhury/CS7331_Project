"""Separate perf and Nsight Compute passes; never mix profiler timings into latency."""
from pathlib import Path
import os
import csv
import signal
import subprocess

CPU_EVENTS = ("cache-misses", "cache-references", "instructions", "cycles", "LLC-load-misses")
GPU_METRICS = ("sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "dram__throughput.avg.pct_of_peak_sustained_elapsed",
               "sm__warps_active.avg.pct_of_peak_sustained_active",
               "gpu__time_duration.sum")



def parse_cpu_counters(path):
    records = []
    with Path(path).open() as stream:
        for values in csv.reader(line for line in stream if line.strip() and not line.startswith("#")):
            if len(values) < 3 or values[2] not in CPU_EVENTS:
                continue
            raw = values[0].strip()
            try:
                count = float(raw)
                status = "passed"
            except ValueError:
                count = None
                status = "unavailable"
            records.append({"event": values[2], "value": count, "unit": values[1] or "count",
                            "status": status, "raw": raw})
    if {r["event"] for r in records} != set(CPU_EVENTS):
        raise ValueError("perf output lacks requested event identities")
    return records

def cpu_command(worker, core, output, control, ack):
    return ["perf", "stat", "-x", ",", "-o", str(output),
            "-e", ",".join(CPU_EVENTS), "-D", "-1",
            "--control=fifo:" + str(control) + "," + str(ack),
            "taskset", "-c", str(core), *worker]


def gpu_command(worker, output):
    # The worker runs 100 backbone passes; Nsight replays every launch it profiles, so only the first bmq_backbone
    # range instance is profiled (one pass) and the other 99 run unprofiled. run_phase_b.py stays byte-identical
    # because registered backend evidence pins its hash.
    return ["ncu", "--nvtx", "--nvtx-include", "bmq_backbone/", "--range-filter", ":0:1",
            "--metrics", ",".join(GPU_METRICS), "--target-processes", "all",
            "--csv", "--log-file", str(output), *worker]


def counter_control(control, ack, command):
    with Path(control).open("w") as stream, Path(ack).open("r") as response:
        stream.write(command + "\n"); stream.flush()
        if response.readline().strip() != "ack":
            raise RuntimeError("perf did not acknowledge counter control")


def run_profile(worker, mode, directory, core, timeout_minutes=10):
    if mode not in ("cpu", "gpu"):
        raise ValueError("Expected CPU or GPU profiling mode")
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    output = directory / "counters.csv"
    if mode == "cpu":
        control, ack = directory / "control.fifo", directory / "ack.fifo"
        os.mkfifo(control); os.mkfifo(ack)
        worker = [*worker, "--perf-control", str(control), "--perf-ack", str(ack)]
        command = cpu_command(worker, core, output, control, ack)
    else:
        command = gpu_command(worker, output)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=60 * timeout_minutes)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        (directory / "stdout.txt").write_text(stdout)
        (directory / "stderr.txt").write_text(stderr)
        raise TimeoutError(f"Profiler exceeded its {timeout_minutes}-minute bound; its workers were stopped")
    (directory / "stdout.txt").write_text(stdout)
    (directory / "stderr.txt").write_text(stderr)
    if process.returncode or not output.is_file():
        raise RuntimeError("Profiler failed; inspect preserved stdout/stderr")
    return {"command": command, "output": str(output), "returncode": process.returncode}
