"""G3 (STATUS 2026-12-03, review fixes): DRAM bytes of one full-frame call, per configuration and variant. Run under
Nsight Compute with --profile-from-start off; the profiled region is one call per frame after 10 warmups.
  ncu --profile-from-start off --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --log-file OUT.csv \\
      python experiments/phase_b/2026-12-03-review-fixes/dram.py --config C --variant V --frames 3
Binding as experiments/phase_b/2026-11-24-reviewer-revision/profile_kernels.py (X7)."""
import argparse
import importlib.util
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec

IMPL = Path(__file__).parent.parent / "2026-11-22-implicit-conv"
spec_ = importlib.util.spec_from_file_location("e2e", IMPL / "e2e.py")
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=fe.CONFIGS, required=True)
    p.add_argument("--variant", choices=["production_fp16", "fp16_best", "int8_best", "fp4_implicit"], required=True)
    p.add_argument("--frames", type=int, default=3)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        spec, entry, root, fp4, frames = fe.setup(args.config)
        if args.variant == "production_fp16":
            h = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
        elif args.variant in ("fp16_best", "int8_best"):
            h = e2e.best_harness(spec, entry, root); h._bmq_config = args.config
            ic.remove(fp4.model); e2e.bind_best(h, args.variant.split("_")[0])
        else:
            h = fp4; fu.configure(None); ic.remove(fp4.model); fu.configure_f3("fp4")
            e2e.install(args.config, fp4, entry, False, qat=True)
        raws = [h.load_frame(f) for f in frames[:args.frames]]
        for raw in raws:
            for _ in range(10):
                h.run(raw)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for raw in raws:
            h.run(raw)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print("done", args.config, args.variant, len(raws), flush=True)


if __name__ == "__main__":
    main()
