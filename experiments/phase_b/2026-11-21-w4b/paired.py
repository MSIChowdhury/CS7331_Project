"""W4b-3: paired SECOND backbone (full - backbone-ablated, wall median) F4 - F3 over the 50 sweep frames, 95% bootstrap."""
import csv, numpy as np
rows = list(csv.DictReader(open("experiments/phase_b/2026-11-21-w4b/" + __import__("sys").argv[1] + "/results.csv")))
g = {(r["frame_id"], r["variant"], r["measurement"]): float(r["wall_median_ms"]) for r in rows}
frames = sorted({r["frame_id"] for r in rows})
bb = lambda v: np.array([g[(f, v, "full")] - g[(f, v, "ablation")] for f in frames])
fr = lambda v: np.array([g[(f, v, "full")] for f in frames])
for name, a, b in (("backbone", bb("fp4_f4"), bb("fp4_f3")), ("frame", fr("fp4_f4"), fr("fp4_f3"))):
    d = a - b
    boot = np.random.default_rng(7331).choice(d, (2000, len(d))).mean(1)
    print(f"{name}: F3 {b.mean():.3f} F4 {a.mean():.3f} ms, F4 - F3 {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}] ({len(d)} frames)")
