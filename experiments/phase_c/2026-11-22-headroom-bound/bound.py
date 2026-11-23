"""C1 (STATUS 2026-11-22): upper bound on what any downstream controller can recover, every config x traced tier.
headroom = (mean of the best static setting - mean of the per-frame best setting) / best static, over controller_test
frames, among accuracy-eligible settings (frozen calibration lookup, src.autotuner.env.Quality) and among all six.
95% CI: frame bootstrap (2000). Also the mean NMS/postprocess share of the frame at the fixed setting (cpu@0.5).
  python experiments/phase_c/2026-11-22-headroom-bound/bound.py > experiments/phase_c/2026-11-22-headroom-bound/bound.txt"""
import json
import random
import statistics
from pathlib import Path
from src.autotuner.env import FIXED, SETTINGS, Quality, Traces, label

PP = Path("experiments/phase_c/2026-11-22-int8-controller-inputs")
T = Path("experiments/phase_c/2026-11-21-f3-transfer-targets")
CELLS = [("pointpillars_kitti", t, PP / "traces" / f"{t}-controller_test", PP / "calibration" / t)
         for t in ("fp16", "bf16", "fp8", "int8", "fp4")]
CELLS += [(c, t, T / c / f"{t}-controller_test", T / c / f"{t}-calibration")
          for c in ("second_kitti", "pointpillars_nuscenes", "dsvt_kitti") for t in ("fp16", "fp4")]


def headroom(traces, tier, frames, settings):
    means = {s: statistics.mean(traces.latency(tier, f, s) for f in frames) for s in settings}
    best = min(means, key=means.get)
    floor = statistics.mean(min(traces.latency(tier, f, s) for s in settings) for f in frames)
    return 100 * (means[best] - floor) / means[best], best, means[best]


rows = []
rng = random.Random(7331)
for config, tier, trace_dir, calibration in CELLS:
    traces, quality = Traces([trace_dir]), Quality([calibration])
    frames = traces.frames[tier]
    eligible = [s for s in SETTINGS if quality.eligible(tier, s)]
    h, best, mean = headroom(traces, tier, frames, eligible)
    boot = sorted(headroom(traces, tier, [rng.choice(frames) for _ in frames], eligible)[0] for _ in range(2000))
    h_all = headroom(traces, tier, frames, SETTINGS)[0]
    share = 100 * statistics.mean(traces.share(tier, f, FIXED) for f in frames)
    row = {"config": config, "tier": tier, "frames": len(frames), "eligible": [label(s) for s in eligible],
           "best_static": label(best), "best_static_ms": mean, "headroom_pct": h,
           "headroom_ci95": [boot[49], boot[1949]], "headroom_all_settings_pct": h_all, "nms_share_fixed_pct": share}
    rows.append(row)
    print(f"{config:22s} {tier:5s} n={len(frames):3d} best {label(best):8s} {mean:7.2f} ms  headroom {h:5.2f}% "
          f"[{boot[49]:.2f}, {boot[1949]:.2f}]  all-settings {h_all:5.2f}%  NMS share {share:5.1f}%", flush=True)
Path(__file__).with_name("bound.json").write_text(json.dumps(rows, indent=2) + "\n")
print(f"max headroom {max(r['headroom_pct'] for r in rows):.2f}% (upper CI {max(r['headroom_ci95'][1] for r in rows):.2f}%);"
      f" max all-settings {max(r['headroom_all_settings_pct'] for r in rows):.2f}%")
