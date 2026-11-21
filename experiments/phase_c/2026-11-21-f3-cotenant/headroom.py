"""R1/R5: per-frame hindsight headroom, same definition as ../2026-11-19-cotenant/headroom.py, FP4 on F3 glue.
headroom = (mean latency of the best static eligible setting - mean per-frame best eligible setting) / best static.
R1: idle F3 FP4 controller_test (all 500 frames, and the 100 co-tenant frames); R5: F3 FP4 under the same co-tenant."""
import statistics
from pathlib import Path
from src.autotuner.env import SETTINGS, TIERS, Quality, Traces, label

I = Path("experiments/phase_c/2026-11-21-f3-controller-inputs")
quality = Quality([I / "calibration" / t for t in TIERS])
idle = Traces([I / "traces" / "fp4-controller_test"])
contended = Traces([Path("experiments/phase_c/2026-11-21-f3-cotenant-traces/pointpillars_kitti/fp4-controller_test")])
ok = [s for s in SETTINGS if quality.eligible("fp4", s)]
print("eligible:", [label(s) for s in ok])
for name, traces, frames in (("idle, 500 test frames", idle, idle.frames["fp4"]),
                             ("idle, co-tenant's 100", idle, contended.frames["fp4"]),
                             ("co-tenant", contended, contended.frames["fp4"])):
    means = {s: statistics.mean(traces.latency("fp4", f, s) for f in frames) for s in ok}
    best = min(means, key=means.get)
    floor = statistics.mean(min(traces.latency("fp4", f, s) for s in ok) for f in frames)
    print(f"fp4 {name:22s} best {label(best)} {means[best]:.3f} ms, oracle {floor:.3f}, headroom "
          f"{100 * (means[best] - floor) / means[best]:.2f}%  | " + " ".join(f"{label(s)}={v:.2f}" for s, v in means.items()))
