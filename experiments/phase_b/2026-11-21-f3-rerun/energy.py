"""F3 rerun energy: FP4 vs matched FP16*, both on F3 glue, same day (no cross-run arithmetic with November).
Same method as scripts/energy_summary.py: full-frame rows, GPU (NVML) + CPU package (RAPL) energy per frame, idle
subtracted, ratio of means over the 200 paired frames with a 95% frame bootstrap (2,000 resamples, seed 7331).
  python experiments/phase_b/2026-11-21-f3-rerun/energy.py > experiments/phase_b/2026-11-21-f3-rerun/energy.txt"""
import csv, json
from pathlib import Path
import numpy as np
from scripts.energy_summary import ratio

B = Path(__file__).parent
rng = np.random.default_rng(7331)
for config in ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"):
    cells = {"fp4": {}, "fp16*": {}}
    for shard in sorted((B / config / "shards").iterdir()):
        cell = "fp16*" if json.loads((shard / "run.json").read_text()).get("matched_baseline") else "fp4"
        for r in csv.DictReader(open(shard / "results.csv")):
            if r["measurement"] == "full":
                g, c, l = float(r["gpu_energy_mj"]), float(r["cpu_energy_mj"]), float(r["latency_median_ms"])
                cells[cell][r["frame_id"]] = {"gpu": g, "cpu": c, "total": g + c, "latency": l}
    frames = sorted(set(cells["fp4"]) & set(cells["fp16*"]))
    assert len(frames) == 200, (config, len(frames))
    out = {k: ratio([cells["fp4"][f][k] for f in frames], [cells["fp16*"][f][k] for f in frames], rng)
           for k in ("gpu", "cpu", "total", "latency")}
    power = {c: np.mean([cells[c][f]["gpu"] for f in frames]) / np.mean([cells[c][f]["latency"] for f in frames]) for c in cells}
    mj = {c: np.mean([cells[c][f]["total"] for f in frames]) for c in cells}
    print(f"{config:22s} FP4/FP16* total x{out['total'][0]:.3f} [{out['total'][1]:.3f},{out['total'][2]:.3f}] "
          f"GPU x{out['gpu'][0]:.3f} CPU x{out['cpu'][0]:.3f} latency x{out['latency'][0]:.3f} | "
          f"GPU+CPU mJ {mj['fp16*']:.1f} -> {mj['fp4']:.1f} | GPU W {power['fp16*']:.1f} -> {power['fp4']:.1f}")
