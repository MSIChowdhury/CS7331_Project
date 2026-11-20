"""Paired per-frame backbone differences for F3, mean ms [95% frame bootstrap CI, 10k resamples, seed 7331]."""
import csv, random, statistics
rows = list(csv.DictReader(open("experiments/phase_b/2026-11-20-fused-e2e-f3/measure/results.csv")))
g = {(r["config"], r["frame_id"], r["variant"], r["measurement"]): float(r["wall_median_ms"]) for r in rows}
bb = lambda c, f, v: g[(c, f, v, "full")] - g[(c, f, v, "ablation")]
rng = random.Random(7331)
def ci(d):
    boots = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    return f"{statistics.mean(d):+.3f} [{boots[250]:+.3f}, {boots[9749]:+.3f}]"
print(__doc__)
for c in ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"):
    fr = sorted({k[1] for k in g if k[0] == c})
    a = [bb(c, f, "fp16_matched_fused") - bb(c, f, "fp16_matched") for f in fr]
    pct = 100 * statistics.mean(a) / statistics.mean(bb(c, f, "fp16_matched") for f in fr)
    b = [bb(c, f, "fp4_f3") - bb(c, f, "fp16_matched_fused") for f in fr]
    fr_ = [g[(c, f, "fp4_f3", "full")] - g[(c, f, "fp16_matched_fused", "full")] for f in fr]
    print(f"  {c:22s} F3a fused-orig FP16* {ci(a)} ({pct:+.1f}%) | F3b FP4 F3 - fused FP16* {ci(b)} | frame {ci(fr_)}")
