"""A2 supplement (not registered, descriptive): measured time of our own NVFP4 packers at each chain layer's input, as a
realistic packing cost for a per-layer CUTLASS chain (the registered score uses a bandwidth lower bound). Layer 1:
quantize_nchw on the FP32 NCHW block input (what our chain does); later layers: quantize_rows on FP32 [M, C] rows,
pessimistic for CUTLASS (its output is FP16, half the bytes read). 10 warmups, 100 calls, CUDA events, median.
bmq:sparse-int8.  python a2_pack.py SHAPES.json OUT.json"""
import json, statistics, sys
from pathlib import Path
import torch
from src.pipeline import implicit_conv as ic


def timed(fn):
    for _ in range(10):
        fn()
    t = []
    for _ in range(100):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize(); t.append(a.elapsed_time(b))
    return statistics.median(t)


ext, empty = ic.load(), torch.empty(0, device="cuda")
shapes, out = json.loads(Path(sys.argv[1]).read_text()), {}
for config, chains in shapes.items():
    for ch in chains:
        ms = []
        for j, l in enumerate(ch["layers"]):
            if j == 0:
                x = torch.randn(1, l["c"], l["h"], l["w"], device="cuda")
                ms.append(timed(lambda: ext.quantize_nchw(x, 1.0, empty)))
            else:
                x = torch.randn(l["h"] * l["w"], l["c"], device="cuda")
                ms.append(timed(lambda: ext.quantize_rows(x, 1.0)))
        out[f"{config}/{ch['block']}"] = {"pack_ms": ms, "total_ms": sum(ms)}
        print(config, ch["block"], round(sum(ms), 4), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
