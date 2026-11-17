"""Phase B per-frame energy at the FP16/FP4 endpoints (FIGURES.md: energy summarized in prose at the endpoints).

Reads the committed characterization CSVs (full-frame rows; gpu/cpu_energy_mj are NVML and AMD package-RAPL energy per
frame with each window's idle power subtracted, N=200 samples, scripts/run_phase_b.py). For each configuration, compares
FP4 with its matched FP16* (decision D1) and with production FP16 (A5 rule), paired by frame: ratio of means with a 95%
frame-bootstrap interval (2,000 resamples, seed 7331), for GPU, CPU package, GPU+CPU energy and latency, plus mean GPU
power (energy / latency). Usage: python3 scripts/energy_summary.py OUT_DIR  (writes OUT_DIR/summary.csv)
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
FIELDS = {"gpu": "gpu_energy_mj", "cpu": "cpu_energy_mj", "latency": "latency_median_ms"}


def ratio(num, den, rng):
    """Ratio of means over paired frames, with a 95% bootstrap interval."""
    num, den = np.array(num), np.array(den)
    idx = rng.integers(0, len(num), (2000, len(num)))
    boot = num[idx].mean(1) / den[idx].mean(1)
    return num.mean() / den.mean(), *np.percentile(boot, (2.5, 97.5))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7331)
    rows = []
    for config in CONFIGS:
        cells = defaultdict(dict)
        for r in csv.DictReader(open(f"results/csvs/phase_b_{config}_characterization.csv")):
            if r["measurement"] != "full":
                continue
            key = "fp16*" if r["backbone_precision"] == "fp16" and "fp4" in r["matched_baseline_for"] else (
                "fp16" if r["backbone_precision"] == "fp16" and not r["matched_baseline_for"] else r["backbone_precision"])
            v = {k: float(r[f]) for k, f in FIELDS.items()}
            v["total"] = v["gpu"] + v["cpu"]
            cells[key][r["frame_id"]] = v
        frames = sorted(set(cells["fp4"]) & set(cells["fp16*"]) & set(cells["fp16"]))
        assert len(frames) == 200, (config, len(frames))
        for reference in ("fp16*", "fp16"):
            row = {"configuration": config, "reference": reference, "frames": len(frames)}
            for k in ("gpu", "cpu", "total", "latency"):
                r_, lo, hi = ratio([cells["fp4"][f][k] for f in frames], [cells[reference][f][k] for f in frames], rng)
                row.update({f"{k}_ratio": round(r_, 4), f"{k}_ci_low": round(lo, 4), f"{k}_ci_high": round(hi, 4)})
            for name, cell in (("fp4", "fp4"), ("reference", reference)):
                gpu = np.mean([cells[cell][f]["gpu"] for f in frames]); lat = np.mean([cells[cell][f]["latency"] for f in frames])
                row.update({f"{name}_gpu_mj": round(gpu, 1), f"{name}_cpu_mj": round(np.mean([cells[cell][f]["cpu"] for f in frames]), 1),
                            f"{name}_latency_ms": round(lat, 3), f"{name}_gpu_power_w": round(gpu / lat, 2)})
            rows.append(row)
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for r in rows:
        print(f"{r['configuration']:22} vs {r['reference']:5}  GPU x{r['gpu_ratio']:.2f} [{r['gpu_ci_low']:.2f},{r['gpu_ci_high']:.2f}]"
              f"  CPU x{r['cpu_ratio']:.2f}  total x{r['total_ratio']:.2f} [{r['total_ci_low']:.2f},{r['total_ci_high']:.2f}]"
              f"  latency x{r['latency_ratio']:.2f}  GPU W {r['reference_gpu_power_w']:.1f}->{r['fp4_gpu_power_w']:.1f}")


if __name__ == "__main__":
    main()
