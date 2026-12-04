"""Score A6 (STATUS 2026-12-04, pre-registered). P1: the tuned twin (per-layer picks) >= 10% faster than the original
kernel on >= 1 config. P2: TensorRT INT8 faster than the tuned twin (best of per-layer picks and best uniform tile per
chain) on >= 3 of 4 configs. P3: CUTLASS FP8 conv sum below our packed FP4 chain total (A4 headless Y1b mean) on all 4.
CPU.  python experiments/phase_b/2026-12-03-iiswc/a6-int8/a6_score.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
bench = json.loads((HERE / "run1" / "a6.json").read_text())
fp8 = json.loads((HERE / "cutlass_fp8.json").read_text())["configs"]
y1b = [json.loads((HERE.parent / "a4-headless" / f"y1b-run{n}" / "bench.json").read_text()) for n in (1, 2, 3)]
out = {"tiles": bench["tiles"], "configs": {}}
for c, rows in bench.items():
    if c == "tiles":
        continue
    t = {"original": 0.0, "per_layer_best": 0.0, "best_uniform": 0.0, "trt_int8": 0.0, "quantize_first": 0.0}
    picks = {}
    for r in rows:
        ms = r["chain_ms"]
        uni = {k: v for k, v in ms.items() if k.startswith("tile")}
        t["original"] += ms["packed_int8"]; t["per_layer_best"] += ms["per_layer_best"]
        t["best_uniform"] += min(uni.values()); t["trt_int8"] += ms["trt_int8"]; t["quantize_first"] += r["quantize_first_ms"]
        picks[r["block"]] = {"uniform": min(uni, key=uni.get), "per_layer": r["per_layer_picks"]}
    t["tuned"] = min(t["per_layer_best"], t["best_uniform"])
    t["cutlass_fp8_conv"] = sum(l["us"] for l in fp8[c]) / 1e3
    t["cutlass_fp8_with_quantize"] = t["cutlass_fp8_conv"] + t["quantize_first"]
    t["packed_fp4"] = float(np.mean([r[c]["total_ms"]["packed_fp4"] for r in y1b]))
    t["tuned_speedup_vs_original"] = t["original"] / t["tuned"]
    out["configs"][c] = {"total_ms": t, "picks": picks}
cf = out["configs"]
out["P1_holds"] = any(v["total_ms"]["per_layer_best"] <= 0.9 * v["total_ms"]["original"] for v in cf.values())
out["P2_holds"] = sum(v["total_ms"]["trt_int8"] < v["total_ms"]["tuned"] for v in cf.values()) >= 3
out["P3_holds"] = all(v["total_ms"]["cutlass_fp8_conv"] < v["total_ms"]["packed_fp4"] for v in cf.values())
(HERE / "a6_results.json").write_text(json.dumps(out, indent=1) + "\n")
for c, v in cf.items():
    print(c, {k: round(x, 4) for k, x in v["total_ms"].items()})
print("P1", out["P1_holds"], "P2", out["P2_holds"], "P3", out["P3_holds"])
