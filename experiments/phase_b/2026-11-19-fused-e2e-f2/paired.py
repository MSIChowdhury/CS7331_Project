import csv, random, statistics
rows = list(csv.DictReader(open("experiments/phase_b/2026-11-19-fused-e2e-f2/measure/results.csv")))
g = {(r["config"], r["frame_id"], r["variant"], r["measurement"]): float(r["wall_median_ms"]) for r in rows}
bb = lambda c, f, v: g[(c, f, v, "full")] - g[(c, f, v, "ablation")]
rng = random.Random(7331)
print("Paired per-frame backbone differences, mean ms [95% frame-bootstrap CI, 10k]")
for c in ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"):
    fr = sorted({k[1] for k in g if k[0] == c}); out = []
    for a, b in (("fp4_unfused", "fp4_fused"), ("fp4_fused", "fp4_fused_fast"), ("fp4_fused_fast", "fp16_matched")):
        d = [bb(c, f, a) - bb(c, f, b) for f in fr]
        boots = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(10000))
        out.append(f"{a}-{b} {statistics.mean(d):+.3f} [{boots[250]:+.3f}, {boots[9749]:+.3f}]")
    d = [g[(c, f, "fp4_fused_fast", "full")] - g[(c, f, "fp16_matched", "full")] for f in fr]
    boots = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    out.append(f"frame F2-FP16* {statistics.mean(d):+.3f} [{boots[250]:+.3f}, {boots[9749]:+.3f}]")
    print(f"  {c:22s} " + " | ".join(out))
