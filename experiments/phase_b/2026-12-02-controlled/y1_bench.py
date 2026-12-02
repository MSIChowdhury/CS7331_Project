"""Y1b (registered 2026-12-02, STATUS): chain-level time of every eligible backbone_2d chain, four kernels, no glue.
bmq:sparse-int8, GPU alone (the runner locks the clock). Per config, the real block inputs of the first sweep frame;
per chain and kernel: 10 warmups, then 100 calls each timed with CUDA events, median. Kernels: TensorRT FP16 and
TensorRT INT8 (X2b weights/scales) on the matched FP16 family; packed INT8 (Y1, same weights/scales); packed FP4
(fine-tuned, seed 7331) on the FP4 family. Kernel order shuffled per chain (--seed).
  python experiments/phase_b/2026-12-02-controlled/y1_bench.py --seed S --output DIR"""
import argparse
import importlib.util
import json
import random
import statistics
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline import trt_chain

IMPL = Path(__file__).parent.parent / "2026-11-22-implicit-conv"
s_ = importlib.util.spec_from_file_location("e2e", IMPL / "e2e.py")
e2e = importlib.util.module_from_spec(s_); s_.loader.exec_module(e2e)


def block_inputs(h, raw):
    seen, hooks = {}, []
    for i, block in enumerate(h.model.backbone_2d.blocks):
        hooks.append(block.register_forward_pre_hook(lambda m, a, i=i: seen.setdefault(i, a[0].float().clone())))
    h.run(raw); torch.cuda.synchronize()
    for hk in hooks:
        hk.remove()
    return seen


def timed(fn, warmup=10, calls=100):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(calls):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--seed", type=int, default=7331)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rng, out = random.Random(args.seed), {}
    with torch.inference_mode():
        for config in fe.CONFIGS:
            spec, entry, root, fp4, frames = fe.setup(config)
            best = e2e.best_harness(spec, entry, root); best._bmq_config = config
            fu.configure_f3("fp4"); e2e.install(config, fp4, entry, False, qat=True)
            x4 = block_inputs(fp4, fp4.load_frame(frames[0]))
            e2e.bind_best(best, "fp16"); x16 = block_inputs(best, best.load_frame(frames[0]))
            kernels = {  # name -> (bind, harness, inputs)
                "trt_fp16": (lambda: e2e.bind_best(best, "fp16"), best, x16),
                "trt_int8": (lambda: e2e.bind_best(best, "int8"), best, x16),
                "packed_int8": (lambda: e2e.bind_best(best, "int8", packed=True), best, x16),
                "packed_fp4": (lambda: (fu.configure_f3("fp4"), e2e.install(config, fp4, entry, False, qat=True)), fp4, x4),
            }
            rows = []
            for i, block in enumerate(best.model.backbone_2d.blocks):
                if ic.chain_spec(block, "fp16") is None:
                    continue
                order = list(kernels); rng.shuffle(order)
                for name in order:
                    bind, h, xs = kernels[name]
                    bind()
                    blk = h.model.backbone_2d.blocks[i]
                    assert "forward" in blk.__dict__, (config, i, name)  # the swapped chain, not the module default
                    ms = timed(lambda: blk(xs[i]))
                    rows.append({"block": i, "kernel": name, "shape": list(xs[i].shape), "median_ms": ms})
                print(config, i, {r["kernel"]: round(r["median_ms"], 4) for r in rows if r["block"] == i}, flush=True)
            total = {k: sum(r["median_ms"] for r in rows if r["kernel"] == k) for k in kernels}
            out[config] = {"chains": rows, "total_ms": total}
            print(config, json.dumps(total), flush=True)
            fu.configure(None)
            for h in (fp4, best):
                ic.remove(h.model); h.remove_diagnostics()
            del fp4, best; torch.cuda.empty_cache()
            (args.output / "bench.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
