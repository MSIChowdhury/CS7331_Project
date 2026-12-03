"""Score A2 (STATUS 2026-12-03). P1: ours < CUTLASS conv sum + packing lower bound on every chain. P2: CUTLASS conv sum
alone < ours on at least one chain. Writes a2_results.json."""
import json
from pathlib import Path

A = Path(__file__).parent
cut = json.loads((A / "cutlass.json").read_text())
ours = json.loads((A / "y1b-same/bench.json").read_text())
gbs = cut["copy_gbs"]
res, p1, p2 = {}, True, False
for config, rows in cut["configs"].items():
    for block in sorted({r["block"] for r in rows}):
        layers = [r for r in rows if r["block"] == block]
        conv = sum(r["us"] for r in layers) / 1e3
        pack = sum(r["h"] * r["w"] * r["c"] * ((4 if r["layer"] == 0 else 2) + 0.5 + 1 / 16) for r in layers) / gbs / 1e6
        mine = {r["kernel"]: r["median_ms"] for r in ours[config]["chains"] if r["block"] == block}
        res[f"{config}/{block}"] = {"layers": len(layers), "cutlass_conv_ms": conv, "pack_lb_ms": pack,
                                    "cutlass_total_ms": conv + pack, **{k + "_ms": v for k, v in mine.items()},
                                    "tiles": [r["tile"] for r in layers]}
        p1 &= mine["packed_fp4"] < conv + pack
        p2 |= conv < mine["packed_fp4"]
out = {"copy_gbs": gbs, "chains": res, "P1_holds": p1, "P2_holds": p2}
(A / "a2_results.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"copy {gbs:.0f} GB/s")
for k, r in res.items():
    print(f"{k:26s} ours {r['packed_fp4_ms']:.3f}  cutlass conv {r['cutlass_conv_ms']:.3f} + pack>= {r['pack_lb_ms']:.3f} "
          f"= {r['cutlass_total_ms']:.3f}  trt_fp16 {r['trt_fp16_ms']:.3f} trt_int8 {r['trt_int8_ms']:.3f}")
print("P1", p1, "P2", p2)
