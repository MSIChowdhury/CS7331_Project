"""A5 (STATUS 2026-12-03): one call of every eligible backbone_2d chain per kernel, under Nsight Compute
(--profile-from-start off; the profiled region is one call per chain after 10 warmups). Kernels and binding as Y1b
(experiments/phase_b/2026-12-02-controlled/y1_bench.py); real block inputs of the first sweep frame.
  ncu --profile-from-start off --set full --csv --log-file OUT.csv python a5_chain.py --config C --kernel K"""
import argparse, importlib.util
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic

Y = Path("experiments/phase_b/2026-12-02-controlled")
s_ = importlib.util.spec_from_file_location("e2e", Y.parent / "2026-11-22-implicit-conv/e2e.py")
e2e = importlib.util.module_from_spec(s_); s_.loader.exec_module(e2e)
s_ = importlib.util.spec_from_file_location("y1", Y / "y1_bench.py")
y1 = importlib.util.module_from_spec(s_); s_.loader.exec_module(y1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=fe.CONFIGS, required=True)
    p.add_argument("--kernel", choices=["trt_fp16", "trt_int8", "packed_int8", "packed_fp4"], required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        spec, entry, root, fp4, frames = fe.setup(args.config)
        if args.kernel == "packed_fp4":
            fu.configure_f3("fp4"); e2e.install(args.config, fp4, entry, False, qat=True); h = fp4
        else:
            h = e2e.best_harness(spec, entry, root); h._bmq_config = args.config
            e2e.bind_best(h, "fp16")
        xs = y1.block_inputs(h, h.load_frame(frames[0]))
        if args.kernel != "packed_fp4":
            e2e.bind_best(h, "int8" if "int8" in args.kernel else "fp16", packed=args.kernel == "packed_int8")
        chains = [i for i, b in enumerate(h.model.backbone_2d.blocks) if "forward" in b.__dict__]
        for i in chains:
            for _ in range(10):
                h.model.backbone_2d.blocks[i](xs[i])
        torch.cuda.synchronize()
        for i in chains:
            torch.cuda.profiler.start()
            torch.cuda._sleep(1000)  # marker kernel: every profiled chain starts with one spin kernel
            h.model.backbone_2d.blocks[i](xs[i]); torch.cuda.synchronize()
            torch.cuda.profiler.stop()
    print("done", args.config, args.kernel, chains, flush=True)


if __name__ == "__main__":
    main()
