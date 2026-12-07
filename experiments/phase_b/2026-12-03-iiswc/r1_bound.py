"""Review response (2026-12-07): bounds for a CUTLASS-main-loop FP4 convolution that packs its output in the epilogue,
from existing headless measurements only (a4_results.json: A2 chain times, Y1b, X3h frames). Per configuration:
  chain_share       our packed-FP4 chain time / packed-FP4 frame (how much of a frame the packed chains cover)
  epilogue_vs_trt   TensorRT INT8 chain - CUTLASS conv chain: the per-frame epilogue cost a packed-output CUTLASS chain
                    could add and still match TensorRT INT8 on the chains
  epilogue_vs_int8_frame  ours - CUTLASS conv - (packed FP4 frame - best INT8 frame): the epilogue cost that would still
                    let the whole packed-FP4 frame match best INT8 (other stages unchanged)
  standalone_pack   CUTLASS + measured packing - CUTLASS conv: what the separate packing passes cost now
CPU.  python experiments/phase_b/2026-12-03-iiswc/r1_bound.py -> r1_bound.json"""
import json
from pathlib import Path

HERE = Path(__file__).parent
R = json.loads((HERE / "a4-headless/a4_results.json").read_text())
out = {}
for c, t in R["A2"]["totals_ms"].items():
    f = R["X3h"][c]["frame"]["ms"]
    gap = f["fp4_implicit"] - f["int8_best"]
    out[c] = {"chain_share": t["ours"] / f["fp4_implicit"], "epilogue_vs_trt": t["trt_int8"] - t["cutlass_conv"],
              "epilogue_vs_int8_frame": t["ours"] - t["cutlass_conv"] - gap,
              "standalone_pack": t["cutlass_measured"] - t["cutlass_conv"], "frame_gap_to_int8": gap,
              "max_frame_gain": (t["ours"] - t["cutlass_conv"]) / f["fp4_implicit"]}
(HERE / "r1_bound.json").write_text(json.dumps(out, indent=1) + "\n")
for c, v in out.items():
    print(c, {k: round(x, 3) for k, x in v.items()})
