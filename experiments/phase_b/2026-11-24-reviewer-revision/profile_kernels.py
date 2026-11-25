"""E1b (registered 2026-11-24, STATUS): per-kernel GPU time of one full frame, descriptive. bmq:sparse-int8, GPU.
For each config and variant (production FP16, packed FP4, TensorRT FP16 chains in the FP4 path), torch.profiler (CUPTI)
over 20 full-frame calls of the first 5 sweep frames after 10 warmups; kernel time per frame summed by kernel name.
  python experiments/phase_b/2026-11-24-reviewer-revision/profile_kernels.py --output DIR"""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline import trt_chain
from src.pipeline.active_dispatch import study_harness_from_spec

IMPL = Path(__file__).parent.parent / "2026-11-22-implicit-conv"
spec_ = importlib.util.spec_from_file_location("e2e", IMPL / "e2e.py")
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--frames", type=int, default=5)
    p.add_argument("--best", action="store_true", help="X7: add fp16_best and int8_best (2026-11-25)")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    out = {}
    with torch.inference_mode():
        for config in fe.CONFIGS:
            spec, entry, root, fp4, frames = fe.setup(config)
            production = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
            best = e2e.best_harness(spec, entry, root) if args.best else None  # X7 (2026-11-25)
            if best is not None:
                best._bmq_config = config

            def bind(mode):
                if best is not None:
                    ic.remove(best.model)
                if mode in ("fp16_best", "int8_best"):
                    ic.remove(fp4.model); e2e.bind_best(best, mode.split("_")[0]); return
                fu.configure(None); ic.remove(fp4.model)
                if mode:
                    fu.configure_f3("fp4")
                if mode == "implicit":
                    e2e.install(config, fp4, entry, False, qat=True)
                if mode == "trt":
                    trt_chain.install(fp4.model)
            out[config] = {}
            variants = [("production_fp16", None), ("fp4_implicit", "implicit"), ("fp4_trt_chain", "trt")]
            if best is not None:
                variants += [("fp16_best", "fp16_best"), ("int8_best", "int8_best")]
            for name, mode in variants:
                h = production if mode is None else best if mode in ("fp16_best", "int8_best") else fp4
                bind(mode)
                raws = [h.load_frame(f) for f in frames[:args.frames]]
                for raw in raws:
                    for _ in range(10):
                        h.run(raw)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for raw in raws:
                        for _ in range(20):
                            h.run(raw)
                    torch.cuda.synchronize()
                calls = 20 * len(raws)
                dev = lambda e: getattr(e, "self_device_time_total", 0)  # us
                rows = sorted(({"name": e.key, "ms_per_frame": dev(e) / 1e3 / calls, "launches_per_frame": e.count / calls}
                               for e in prof.key_averages() if dev(e) > 0), key=lambda r: -r["ms_per_frame"])
                out[config][name] = {"gpu_ms_per_frame": sum(r["ms_per_frame"] for r in rows), "kernels": rows}
                print(config, name, round(out[config][name]["gpu_ms_per_frame"], 3), flush=True)
            fu.configure(None); ic.remove(fp4.model)
            for h in (fp4, production, best):
                if h is not None:
                    ic.remove(h.model); h.remove_diagnostics()
            del fp4, production, best; torch.cuda.empty_cache()
            (args.output / "kernels.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
