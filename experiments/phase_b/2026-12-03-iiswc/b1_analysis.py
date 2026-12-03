"""Score B1 (STATUS 2026-12-03, pre-registered) and write b1_results.json, which render_final_results.py reads.
Rules: 4-seed mean FP4 Car AP_R11 moves at most 0.5 points from the 250-frame recipe; SECOND stays more than
4 points below production FP16; fine-tuned INT8 stays within 0.36 points of production FP16."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from render_final_results import production_accuracy

H, I = Path("experiments/phase_b/2026-12-03-iiswc"), Path("experiments/phase_b/2026-11-22-implicit-conv")
SEEDS = (7331, 7332, 7333, 7334)
ap = lambda p: json.loads(Path(p).read_text())["car_moderate_ap_r11"]
old_dirs = ["accuracy-qat"] + [f"accuracy-qat-seed{s}" for s in SEEDS[1:]]
out = {}
for c in ("pointpillars_kitti", "second_kitti", "dsvt_kitti"):
    full = [ap(H / f"accuracy-qat-full-seed{s}/{c}/accuracy.json") for s in SEEDS]
    old = [ap(I / d / c / "accuracy.json") for d in old_dirs]
    prod = production_accuracy(c)
    int8 = ap(H / f"accuracy-int8-full/{c}/accuracy.json")
    int8_old = ap(f"experiments/phase_b/2026-11-25-best-baselines/accuracy-int8_best/{c}/accuracy.json")
    m, mo = statistics.mean(full), statistics.mean(old)
    out[c] = {"fp4_full": full, "fp4_full_mean": m, "fp4_full_sd": statistics.stdev(full), "fp4_250_mean": mo,
              "fp4_shift": m - mo, "production_fp16": prod, "int8_full": int8, "int8_250": int8_old,
              "fp4_shift_holds": abs(m - mo) <= 0.5, "int8_holds": abs(int8 - prod) <= 0.36}
    if c == "second_kitti":
        out[c]["second_gap_holds"] = prod - m > 4
Path(H / "b1_results.json").write_text(json.dumps(out, indent=2) + "\n")
for c, r in out.items():
    print(f"{c}: FP4 {r['fp4_full_mean']:.2f}+-{r['fp4_full_sd']:.2f} (250f {r['fp4_250_mean']:.2f}, shift {r['fp4_shift']:+.2f}) "
          f"vs prod {r['fp4_full_mean']-r['production_fp16']:+.2f}; INT8 {r['int8_full']:.2f} (250f {r['int8_250']:.2f}) "
          f"vs prod {r['int8_full']-r['production_fp16']:+.2f}; holds: " + str({k: v for k, v in r.items() if k.endswith('holds')}))
