"""W4a (STATUS 2026-11-21, descriptive): where the gap between fused FP4 and production FP16 goes.

Per config, first 10 sweep frames: production FP16 (inventory engine), fused FP16* and fused FP4 (F3 glue). For the
full frame and the backbone-ablated frame (Phase B method): wall median of 20 calls after 10 warmups, and CUDA kernel
time by bucket (torch.profiler, same buckets as ../2026-11-20-fused-e2e-f3/prof.py). Backbone = full - ablated.
  python experiments/phase_b/2026-11-21-production-gap/prof.py > experiments/phase_b/2026-11-21-production-gap/profile.txt
"""
import collections, json, os, statistics, time
import torch
from torch.profiler import profile, ProfilerActivity
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline import fused_lowering as fu
from src.pipeline.active_dispatch import study_harness_from_spec

FRAMES = 10
OUT = os.path.join(os.path.dirname(__file__), "profile.json")


def bucket(n):
    if "gather_pack" in n or "gather_half" in n: return "gather"
    if any(k in n for k in ("epilogue_rows", "epilogue_conv", "epilogue_deconv")): return "epilogue"
    if "pack" in n.lower() and "unpack" not in n.lower(): return "pack"
    if any(k in n.lower() for k in ("cutlass", "gemm", "xmma", "conv", "implicit", "sm80", "sm90", "sm100", "sm120", "cudnn")):
        return "gemm/conv"
    if any(s in n for s in ("copy", "Copy", "fill", "Fill", "pad", "index", "Index", "cat", "Cat")): return "copy/pad/fill"
    return "other"


def measure(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    wall = []
    for _ in range(20):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); wall.append((time.perf_counter() - t) * 1000)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(20): fn()
        torch.cuda.synchronize()
    kernels = collections.Counter()
    for e in p.events():
        if e.device_type.name == "CUDA":
            kernels[bucket(e.name)] += e.device_time_total / 20 / 1000
    return statistics.median(wall), kernels


torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
results = {}
with torch.inference_mode():
    for config in fe.CONFIGS:
        spec, entry, root, fp4, frames = fe.setup(config)
        matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
        fp16_star = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
        production = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
        variants = (("production_fp16", production, None), ("fp16_star_fused", fp16_star, "fp16"), ("fp4_fused", fp4, "fp4"))
        acc = {v: {"full_wall": [], "ablated_wall": [], "full": collections.Counter(), "ablated": collections.Counter()}
               for v, _, _ in variants}
        for frame in frames[:FRAMES]:
            for name, h, glue in variants:
                fu.configure(None)
                if glue: fu.configure_f3(glue)
                raw = h.load_frame(frame); cached, hb, _ = h.check_frame(raw)
                for kind, stage in (("full", "full"), ("ablated", "backbone")):
                    wall, kernels = measure(h.condition(raw, "full" if kind == "full" else "ablation", stage, cached, hb))
                    acc[name][kind + "_wall"].append(wall)
                    acc[name][kind].update({k: v / FRAMES for k, v in kernels.items()})
        fu.configure(None)
        results[config] = {}
        for name, a in acc.items():
            full, abl = statistics.mean(a["full_wall"]), statistics.mean(a["ablated_wall"])
            backbone_kernels = {k: round(a["full"][k] - a["ablated"][k], 3) for k in sorted(set(a["full"]) | set(a["ablated"]))}
            results[config][name] = {"frame_wall_ms": round(full, 3), "backbone_wall_ms": round(full - abl, 3),
                                     "frame_kernel_ms": round(sum(a["full"].values()), 3),
                                     "backbone_kernel_ms_by_bucket": backbone_kernels,
                                     "backbone_kernel_ms": round(sum(backbone_kernels.values()), 3)}
            r = results[config][name]
            print(f"{config:22s} {name:16s} frame {r['frame_wall_ms']:7.2f} | backbone wall {r['backbone_wall_ms']:6.2f} "
                  f"kernels {r['backbone_kernel_ms']:6.2f} {backbone_kernels}", flush=True)
        for h in (fp4, fp16_star, production):
            h.remove_diagnostics()
        del fp4, fp16_star, production; torch.cuda.empty_cache()
        with open(OUT, "w") as stream:
            json.dump(results, stream, indent=2)
