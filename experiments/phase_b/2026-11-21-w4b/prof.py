"""W4b-1: FP4 data-prep kernel ms per full SECOND frame, F3 vs F4 packer (torch.profiler, frame 0, 20 frames after
10 warmups; same buckets as ../2026-11-20-fused-e2e-f3/prof.py plus the F4 kernels)."""
import collections, torch
from torch.profiler import profile, ProfilerActivity
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu

def bucket(n):
    if "gather_pack" in n or "quantize_rows_f4" in n or "gather_packed_f4" in n: return "data_prep"
    if any(k in n for k in ("epilogue_rows", "epilogue_conv", "epilogue_deconv")): return "epilogue"
    if "cutlass" in n.lower() or "gemm" in n.lower(): return "gemm"
    return "other"

with torch.inference_mode():
    for config in ("second_kitti",):
        spec, entry, root, fp4, frames = fe.setup(config)
        raw = fp4.load_frame(frames[0]); cached, hb, _ = fp4.check_frame(raw)
        fn = fp4.condition(raw, "full", "full", cached, hb)
        for packer in ("f3", "f4"):
            fu.configure(packer, True, False)
            for _ in range(10): fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(20): fn()
                torch.cuda.synchronize()
            t = collections.Counter()
            for e in p.events():
                if e.device_type.name == "CUDA":
                    t[bucket(e.name)] += e.device_time_total / 20 / 1000
            print(config, packer, f"total {sum(t.values()):.3f}", {k: round(v, 3) for k, v in sorted(t.items())}, flush=True)
        fu.configure(None)
