"""F3 kernel profile: CUDA kernel ms per full frame by bucket (torch.profiler, frame 0, 20 frames after 10 warmups).
Name-based buckets, summed kernel time, no overlap accounting; same method as the F1/F2 profiles."""
import collections, torch
from torch.profiler import profile, ProfilerActivity
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline import fused_lowering as fu
from src.pipeline.active_dispatch import study_harness_from_spec

def bucket(n):
    if "gather_pack" in n: return "gather_pack"
    if any(k in n for k in ("epilogue_rows", "epilogue_conv", "epilogue_deconv")): return "epilogue"  # not cutlass CollectiveEpilogue
    if "pack" in n.lower() and "unpack" not in n.lower(): return "pack_two_level"
    if "cutlass" in n.lower() or "Gemm" in n or "gemm" in n: return "gemm"
    if any(s in n for s in ("copy", "Copy", "fill", "Fill", "pad", "index", "Index", "cat", "Cat")): return "copy/pad/fill"
    return "other"

with torch.inference_mode():
    for config in fe.CONFIGS:
        spec, entry, root, fp4, frames = fe.setup(config)
        matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
        fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
        for name, h, *setting in (("fp16_matched", fp16, None, False, False), ("fp16_matched_fused", fp16, None, True, True),
                                     ("fp4_f2", fp4, "f2", False, False), ("fp4_f3", fp4, "f3", True, False)):
            raw = h.load_frame(frames[0]); cached, hb, _ = h.check_frame(raw)
            fn = h.condition(raw, "full", "full", cached, hb)
            fu.configure(*setting)
            for _ in range(10): fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(20): fn()
                torch.cuda.synchronize()
            t = collections.Counter()
            for e in p.events():
                if e.device_type.name == "CUDA":
                    t[bucket(e.name)] += e.device_time_total / 20 / 1000
            print(config, name, f"total {sum(t.values()):.3f}", {k: round(v, 3) for k, v in sorted(t.items())}, flush=True)
        fu.configure(None)
        for h in (fp4, fp16): h.remove_diagnostics()
        del fp4, fp16; torch.cuda.empty_cache()
