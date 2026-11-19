import collections, torch
from torch.profiler import profile, ProfilerActivity
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
with torch.inference_mode():
    for config in fe.CONFIGS:
        _, _, _, h, frames = fe.setup(config)
        raw = h.load_frame(frames[0]); cached, hb, _ = h.check_frame(raw); h.remove_diagnostics()
        fn = h.condition(raw, "full", "full", cached, hb)
        for on, fast in ((False, False), (True, False), (True, True)):
            fu.use_fused(on, fast)
            for _ in range(10): fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(20): fn()
                torch.cuda.synchronize()
            t = collections.Counter()
            for e in p.events():
                if e.device_type.name == "CUDA":
                    n = e.name
                    k = ("gather_pack" if "gather_pack" in n else "pack_two_level" if "pack" in n.lower() and "unpack" not in n.lower()
                         else "fp4_gemm" if "cutlass" in n.lower() or "Gemm" in n else "copy/pad/fill" if any(s in n for s in ("copy", "Copy", "fill", "Fill", "pad", "index", "Index", "cat", "Cat")) else "other")
                    t[k] += e.device_time_total / 20 / 1000
            print(config, ("fused_f2" if fast else "fused_f1") if on else "unfused", {k: round(v, 3) for k, v in sorted(t.items())}, flush=True)
        fu.use_fused(False); del h; torch.cuda.empty_cache()
