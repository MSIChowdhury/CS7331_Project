"""Score A7 (STATUS 2026-12-04, pre-registered). P1: TensorRT INT8 below packed FP4 in all 16 (config, B) cells.
P2: packed FP4 / TensorRT INT8 chain ratio at B=16 within 25% of its B=1 value on >= 3 of 4 configs. P3: per-frame
chain time at B=16 <= 0.8x B=1 for every kernel and config. CPU.  python .../a7-batch/a7_score.py"""
import json
from pathlib import Path

HERE = Path(__file__).parent
run = json.loads((HERE / "run1" / "a7.json").read_text())
out, p1, p2n, p3 = {}, True, 0, True
for c, rec in run.items():
    tot = rec["total_ms"]
    per_frame = {b: {k: v / int(b) for k, v in t.items()} for b, t in tot.items()}
    ratio = {b: t["packed_fp4"] / t["trt_int8"] for b, t in tot.items()}
    amort = {k: per_frame["16"][k] / per_frame["1"][k] for k in tot["1"]}
    cell_p1 = {b: t["trt_int8"] < t["packed_fp4"] for b, t in tot.items()}
    p1 &= all(cell_p1.values())
    p2 = abs(ratio["16"] / ratio["1"] - 1) <= 0.25
    p2n += p2
    p3 &= all(v <= 0.8 for v in amort.values())
    out[c] = {"total_ms": tot, "per_frame_ms": per_frame, "fp4_over_int8": ratio, "b16_over_b1_per_frame": amort,
              "int8_below_fp4": cell_p1, "ratio_within_25pct": p2}
out["P1_holds"], out["P2_holds"], out["P3_holds"] = p1, p2n >= 3, p3
(HERE / "a7_results.json").write_text(json.dumps(out, indent=1) + "\n")
for c in run:
    print(c, {b: round(r, 3) for b, r in out[c]["fp4_over_int8"].items()}, {k: round(v, 3) for k, v in out[c]["b16_over_b1_per_frame"].items()})
print("P1", p1, "P2", out["P2_holds"], "P3", p3)
