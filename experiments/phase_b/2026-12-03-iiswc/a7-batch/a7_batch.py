"""A7 (STATUS 2026-12-04, pre-registered): Y1b's chain bench at batch B in {1, 4, 8, 16}. bmq:sparse-int8, GPU alone,
clock locked by the runner. Per config, the real block inputs of the first 16 sweep frames, stacked along the batch
dimension (the first B for batch B). Kernels and binding as y1_bench.py: TensorRT FP16 and INT8 chains (one engine
per input shape), packed INT8, packed FP4. Per chain, kernel and B: 10 warmups, 100 CUDA-event-timed calls, median;
kernel order shuffled per (chain, B).
  python experiments/phase_b/2026-12-03-iiswc/a7-batch/a7_batch.py --seed S --output DIR"""
import argparse
import importlib.util
import json
import random
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic

CTRL = Path(__file__).parent.parent.parent / "2026-12-02-controlled"
s_ = importlib.util.spec_from_file_location("y1_bench", CTRL / "y1_bench.py")
y1 = importlib.util.module_from_spec(s_); s_.loader.exec_module(y1)
e2e = y1.e2e
BATCHES = (1, 4, 8, 16)


def stacked(h, frames):
    per = [y1.block_inputs(h, h.load_frame(f)) for f in frames]
    return {i: torch.cat([p[i].cpu() for p in per]) for i in per[0]}  # host copy: DSVT at B=16 does not fit beside the engines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--seed", type=int, default=7331)
    p.add_argument("--configs", nargs="+", default=list(fe.CONFIGS))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rng, out = random.Random(args.seed), {}
    with torch.inference_mode():
        for config in args.configs:
            spec, entry, root, fp4, frames = fe.setup(config)
            best = e2e.best_harness(spec, entry, root); best._bmq_config = config
            fu.configure_f3("fp4"); e2e.install(config, fp4, entry, False, qat=True)
            x4 = stacked(fp4, frames[:max(BATCHES)])
            e2e.bind_best(best, "fp16"); x16 = stacked(best, frames[:max(BATCHES)])
            kernels = {
                "trt_fp16": (lambda: e2e.bind_best(best, "fp16"), best, x16),
                "trt_int8": (lambda: e2e.bind_best(best, "int8"), best, x16),
                "packed_int8": (lambda: e2e.bind_best(best, "int8", packed=True), best, x16),
                "packed_fp4": (lambda: (fu.configure_f3("fp4"), e2e.install(config, fp4, entry, False, qat=True)), fp4, x4),
            }
            rows = []
            for i, block in enumerate(best.model.backbone_2d.blocks):
                if ic.chain_spec(block, "fp16") is None:
                    continue
                for b in BATCHES:
                    order = list(kernels); rng.shuffle(order)
                    for name in order:
                        bind, h, xs = kernels[name]
                        bind()
                        blk = h.model.backbone_2d.blocks[i]
                        assert "forward" in blk.__dict__, (config, i, name)
                        x = xs[i][:b].contiguous().cuda()
                        ms = y1.timed(lambda: blk(x))
                        rows.append({"block": i, "batch": b, "kernel": name, "shape": list(x.shape), "median_ms": ms})
                        blk.__dict__.get("_bmq_trt", {}).clear(); del x; torch.cuda.empty_cache()  # one engine at a time
                    print(config, i, b, {r["kernel"]: round(r["median_ms"], 4) for r in rows
                                         if r["block"] == i and r["batch"] == b}, flush=True)
            total = {str(b): {k: sum(r["median_ms"] for r in rows if r["kernel"] == k and r["batch"] == b) for k in kernels}
                     for b in BATCHES}
            out[config] = {"chains": rows, "total_ms": total}
            print(config, json.dumps(total), flush=True)
            fu.configure(None)
            for h in (fp4, best):
                ic.remove(h.model); h.remove_diagnostics()
            del fp4, best, x4, x16; torch.cuda.empty_cache()
            (args.output / "a7.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
