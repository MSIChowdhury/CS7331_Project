"""W4c follow-up: kernel ms per full DSVT frame, production FP16 vs production FP16 with FP4 linears (torch.profiler,
first sweep frame, 20 calls after 10 warmups). Buckets: FP4 data prep, FP4 GEMM, epilogue, GEMM (FP16), casts/copies, other."""
import collections, torch
from torch.profiler import profile, ProfilerActivity
from scripts.dsvt_production_fp4 import harnesses, KITTI
import json

def bucket(n):
    if "gather_pack" in n: return "fp4_data_prep"
    if any(k in n for k in ("epilogue_rows", "epilogue_conv", "epilogue_deconv")): return "fp4_epilogue"
    if "cutlass" in n.lower() and ("Sm120" in n or "sm120" in n or "BlockScaled" in n or "e2m1" in n): return "fp4_gemm"
    if any(k in n.lower() for k in ("gemm", "cutlass", "xmma", "sm80", "sm90", "cublas", "conv", "cudnn")): return "fp16_gemm/conv"
    if any(s in n for s in ("copy", "Copy", "cast", "Cast", "to_", "fill", "cat")): return "casts/copies"
    return "other"

with torch.inference_mode():
    production, hybrid, _, _ = harnesses()
    frame = json.loads(KITTI.read_text())["roles"]["sweep"][0]
    for name, h in (("production_fp16", production), ("production_fp16_fp4_linears", hybrid)):
        raw = h.load_frame(frame); cached, hb, _ = h.check_frame(raw)
        fn = h.condition(raw, "full", "full", cached, hb)
        for _ in range(10): fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(20): fn()
            torch.cuda.synchronize()
        t, names = collections.Counter(), collections.Counter()
        for e in p.events():
            if e.device_type.name == "CUDA":
                t[bucket(e.name)] += e.device_time_total / 20 / 1000
                names[e.name[:90]] += e.device_time_total / 20 / 1000
        print(name, f"total {sum(t.values()):.3f}", {k: round(v, 3) for k, v in sorted(t.items())}, flush=True)
        for n, v in names.most_common(8): print(f"   {v:7.3f}  {n}")
