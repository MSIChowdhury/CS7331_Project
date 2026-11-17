"""Clock pilot (go/no-go criterion C1, pre-declared 2026-11-17 in STATUS.md).

Workload: the recorded backbone GEMM-path calls of frame 0 of each configuration (several forwards; normalized per
forward), as FP16* torch.mm, unfused FP4 (pack + GEMM, the current path) and fused FP4 (inputs already packed; N = 16
calls fall back to unfused). Graphics clock locked with nvidia-smi -lgc at each level (memory clock left at default),
always reset with -rgc. Energy from the NVML total-energy counter over >= 1 s of back-to-back forwards; idle power at
the same locked clock over an equal window is subtracted (as the Phase B energy method). Two passes in opposite clock
order. C1: per configuration, FP4's energy at FP16*'s optimal clock vs at its own optimum (and the reverse); >= 10%
means the precision-aware clock controller is worth building.
  python -m scripts.clock_pilot --output R.json   (needs --cap-add SYS_ADMIN for clock locking)
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import pynvml
import torch
from scripts.fp4_breakeven import E2M1_MAX, E4M3_MAX, setup
from scripts.fp4_extensions import load_fused
from scripts.render_fp4_breakeven import GEMMS_PER_FORWARD
from src.pipeline.fast_lowering import load_cached_fp4

BASE = Path("experiments/phase_b/2026-11-16-fp4-breakeven")
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
CLOCKS = (1200, 1600, 2000, 2400, 2800, 3090)
WINDOW_S = 1.0


def lock(mhz):
    subprocess.run(["nvidia-smi", "-lgc", f"{mhz},{mhz}"], check=True, capture_output=True)


def reset():
    subprocess.run(["nvidia-smi", "-rgc"], check=False, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    setup(args.core)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    energy_j = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000.0
    packed, fused = load_cached_fp4(), load_fused()
    gen = torch.Generator(device="cuda").manual_seed(7331)
    glob = lambda t: float(t.abs().max()) / (E2M1_MAX * E4M3_MAX)
    rows = []
    try:
        for config in CONFIGS:
            frame = json.loads((BASE / f"shapes-{config}.json").read_text())["frames"][0]["calls"]
            calls = [tuple(c) for c in frame]
            forwards = len(calls) / GEMMS_PER_FORWARD[config]
            ops = {}
            with torch.inference_mode():
                for m, n, k in set(calls):
                    a = torch.randn(m, k, device="cuda", generator=gen)
                    w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
                    ga, gw = glob(a), glob(w)
                    pa, sa, _ = packed.pack(a, m, n, True, ga, False)
                    pw, sw, _ = packed.pack(w, m, n, False, gw, False)
                    norm = torch.tensor([1.0], device="cuda")
                    ops[(m, n, k)] = (a, a.half(), w.t().contiguous().half(), pa, sa, pw, sw, ga * gw, ga, norm)

            def fp16():
                for s in calls:
                    torch.mm(ops[s][1], ops[s][2])

            def fp4_unfused():
                for m, n, k in calls:
                    a, _, _, _, _, pw, sw, alpha, ga, _ = ops[(m, n, k)]
                    packed.gemm(*packed.pack(a, m, n, True, ga, False)[:2], pw, sw, m, n, k, alpha)

            def fp4_fused():
                for m, n, k in calls:
                    a, _, _, pa, sa, pw, sw, alpha, ga, norm = ops[(m, n, k)]
                    if n % 32:
                        packed.gemm(*packed.pack(a, m, n, True, ga, False)[:2], pw, sw, m, n, k, alpha)
                    else:
                        fused.fused_gemm(pa, sa, pw, sw, norm, m, n, k, alpha)

            variants = {"fp16": fp16, "fp4_unfused": fp4_unfused, "fp4_fused": fp4_fused}
            with torch.inference_mode():
                for sweep, clocks in enumerate((CLOCKS, CLOCKS[::-1])):
                    for mhz in clocks:
                        lock(mhz)
                        torch.cuda.synchronize(); time.sleep(0.3)
                        e0, t0 = energy_j(), time.perf_counter()
                        time.sleep(WINDOW_S)
                        idle_w = (energy_j() - e0) / (time.perf_counter() - t0)
                        for name, fn in variants.items():
                            for _ in range(3):
                                fn()
                            torch.cuda.synchronize()
                            reps, e0, t0 = 0, energy_j(), time.perf_counter()
                            while time.perf_counter() - t0 < WINDOW_S:
                                fn(); reps += 1
                                torch.cuda.synchronize()
                            elapsed, energy = time.perf_counter() - t0, energy_j() - e0
                            per = reps * forwards
                            rows.append({"config": config, "pass": sweep, "clock_mhz": mhz, "variant": name,
                                         "ms_per_forward": 1000 * elapsed / per, "idle_w": idle_w,
                                         "total_mj_per_forward": 1000 * energy / per,
                                         "active_mj_per_forward": 1000 * (energy - idle_w * elapsed) / per,
                                         "power_w": energy / elapsed,
                                         "observed_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)})
                            r = rows[-1]
                            print(f"{config} pass{sweep} {mhz} MHz {name}: {r['ms_per_forward']:.3f} ms, "
                                  f"{r['active_mj_per_forward']:.2f} mJ active, {r['power_w']:.1f} W (idle {idle_w:.1f} W)", flush=True)
            del ops
            torch.cuda.empty_cache()
    finally:
        reset()
    args.output.write_text(json.dumps({"kind": "clock_pilot", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                       "clocks": CLOCKS, "window_s": WINDOW_S, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
