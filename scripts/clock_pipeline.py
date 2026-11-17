"""Full-pipeline clock check (approved 2026-11-17): PointPillars/KITTI per-frame latency and energy at locked
graphics clocks, for production FP16, matched FP16* (the FP4 family's baseline, decision D1) and FP4.

Same harnesses and instruments as Phase B: study_harness_from_spec, full-frame condition, cudaEvent/wall timing
(10 warmups, 100 repeats, median) and EnergyMeter (NVML GPU + AMD package RAPL, 200 samples at 10 ms, idle measured at
the same locked clock and subtracted). Frames: the first --frames of the frozen sweep role. Two passes in opposite
clock order; clocks always reset with nvidia-smi -rgc. Needs --cap-add SYS_ADMIN and the RAPL mount at /host-powercap.
  python -m scripts.clock_pipeline --output DIR [--frames 12]
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import time
import torch
from scripts.clock_pilot import lock, reset
from scripts.run_active_study import baseline_evidence, matched_baselines
from scripts.run_phase0 import measure
from src.metrics.energy import EnergyMeter
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS

INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")
MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
CLOCKS = (1200, 1600, 2000, 2400, 2800, 3090)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import os
    os.sched_setaffinity(0, {2})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    entry = next(e for e in json.loads(INVENTORY.read_text())["configs"] if e["id"] == spec["id"])
    matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
    root = Path("data/kitti").resolve()
    frames = json.loads(MANIFEST.read_text())["roles"]["sweep"][:args.frames]
    deadline = time.monotonic() + 4 * 3600
    args.output.mkdir(parents=True)
    rows = []
    try:
        with torch.inference_mode():
            variants = {"fp16": study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"]),
                        "fp16_matched": study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched)),
                        "fp4": study_harness_from_spec(spec, "fp4", root, entry["precision"]["fp4"])}
            work = {}
            for name, harness in variants.items():
                for frame in frames:
                    raw = harness.load_frame(frame)
                    cached, head_batch, _ = harness.check_frame(raw)
                    work[(name, frame)] = harness.condition(raw, "full", "full", cached, head_batch)
                harness.remove_diagnostics()
            for sweep, clocks in enumerate((CLOCKS, CLOCKS[::-1])):
                for mhz in clocks:
                    lock(mhz)
                    torch.cuda.synchronize(); time.sleep(0.5)
                    meter = EnergyMeter()  # idle at this locked clock
                    for name in variants:
                        for frame in frames:
                            function = work[(name, frame)]
                            wall, cuda = measure(function, 10, 100, deadline)
                            energy = meter.measure(function, deadline)
                            rows.append({"pass": sweep, "clock_mhz": mhz, "variant": name, "frame_id": frame,
                                         "wall_median_ms": statistics.median(wall), "cuda_median_ms": statistics.median(cuda),
                                         "gpu_mj": energy["gpu_idle_subtracted_mj_per_iteration"],
                                         "cpu_mj": energy["cpu_package_idle_subtracted_mj_per_iteration"],
                                         "gpu_gross_mj": energy["gpu_gross_mj_per_iteration"],
                                         "gpu_idle_w": meter.idle["gpu_power_w"], "cpu_idle_w": meter.idle["cpu_package_power_w"],
                                         "observed_clock": subprocess.check_output(["nvidia-smi", "--query-gpu=clocks.gr",
                                                                                    "--format=csv,noheader"], text=True).strip()})
                        r = [x for x in rows if x["clock_mhz"] == mhz and x["variant"] == name and x["pass"] == sweep]
                        print(f"pass{sweep} {mhz} MHz {name}: {statistics.mean(x['wall_median_ms'] for x in r):.2f} ms, "
                              f"GPU {statistics.mean(x['gpu_mj'] for x in r):.1f} mJ + CPU {statistics.mean(x['cpu_mj'] for x in r):.1f} mJ "
                              f"(idle GPU {meter.idle['gpu_power_w']:.1f} W)", flush=True)
                    meter.close()
    finally:
        reset()
        if rows:
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
            (args.output / "run.json").write_text(json.dumps({
                "kind": "clock_pipeline", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "frames": frames,
                "clocks": CLOCKS, "matched_family": matched["family"], "complete": len(rows) == 2 * len(CLOCKS) * 3 * len(frames)},
                indent=2) + "\n")


if __name__ == "__main__":
    main()
