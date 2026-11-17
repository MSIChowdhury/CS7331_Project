"""Measured fused FP4 on a real block: DSVT's FFN (claim B1, pre-declared 2026-11-17 in STATUS.md).

Block: x (M x 192, LayerNorm output) -> linear 192->384 + bias -> GELU -> linear 384->192 + bias -> + x -> LayerNorm.
Variants, timed as a whole block (CUDA events, 10 warmups, 100 repeats, medians, one pinned core, TF32 off):
  fp16_fused     FP16*: cuBLASLt matmul with its own fused bias + GELU epilogue, then addmm, residual, LayerNorm
  fp16_plain     FP16*: linear, GELU, linear, residual, LayerNorm as separate kernels (reference only)
  fp4_unfused    the current FP4 path: pack x, GEMM (BF16 out), bias + GELU, pack h, GEMM, bias, residual, LayerNorm
  fp4_fused      pack x once; first GEMM writes NVFP4 with bias + GELU in its epilogue; second GEMM consumes it
  fp4_fused_ln   as fp4_fused without the x packing pass, i.e. if the preceding LayerNorm wrote NVFP4 (a bound)
Synthetic Gaussian operands with DSVT's shapes; frozen global scales from an FP32 reference pass. Every recorded DSVT
M for this block is timed, and per-forward totals use the recorded call counts (calls / 78 GEMMs per forward).
  python -m scripts.fp4_block --output R.json [--seed S]
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from scripts.fp4_breakeven import E2M1_MAX, E4M3_MAX, setup, timed
from scripts.render_fp4_breakeven import GEMMS_PER_FORWARD
from src.pipeline.fast_lowering import load_cached_fp4

SHAPES = Path("experiments/phase_b/2026-11-16-fp4-breakeven/shapes-dsvt_kitti.json")
D, FF = 192, 384


def load_act():
    from torch.utils.cpp_extension import load
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    cache = Path("experiments/phase_b/2026-11-17-fp4-block/cache")
    cache.mkdir(parents=True, exist_ok=True)
    return load(name="bmq_nvfp4_fused_act_sm120", sources=["src/pipeline/native/nvfp4_fused_act.cpp",
                                                           "src/pipeline/native/nvfp4_fused_act.cu"],
                build_directory=str(cache), extra_include_paths=["/opt/cutlass/include", "/opt/cutlass/tools/util/include"],
                extra_cflags=["-O2"], extra_cuda_cflags=["-O2", "--expt-relaxed-constexpr", "-gencode=arch=compute_120a,code=sm_120a"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7331)
    parser.add_argument("--core", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    setup(args.core)
    packed, act = load_cached_fp4(), load_act()
    record = json.loads(SHAPES.read_text())
    calls = Counter(tuple(c) for f in record["frames"] for c in f["calls"])
    forwards = sum(calls.values()) / GEMMS_PER_FORWARD["dsvt_kitti"]
    block_calls = {m: c for (m, n, k), c in calls.items() if (n, k) == (FF, D)}  # one per FFN block
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    glob = lambda t: float(t.abs().max()) / (E2M1_MAX * E4M3_MAX)
    w1 = torch.randn(FF, D, device="cuda", generator=gen) / D ** .5
    w2 = torch.randn(D, FF, device="cuda", generator=gen) / FF ** .5
    b1 = torch.randn(FF, device="cuda", generator=gen) * 0.1
    b2 = torch.randn(D, device="cuda", generator=gen) * 0.1
    deadline = time.monotonic() + 4 * 3600
    rows = []
    with torch.inference_mode():
        for m in sorted(block_calls):
            x = torch.randn(m, D, device="cuda", generator=gen)
            ref_h = F.gelu(x @ w1.t() + b1)
            reference = F.layer_norm(ref_h @ w2.t() + b2 + x, (D,))
            gx, g1, g2, gh = glob(x), glob(w1), glob(w2), glob(ref_h)
            pw1, sw1, _ = packed.pack(w1, m, FF, False, g1, False)
            pw2, sw2, _ = packed.pack(w2, m, D, False, g2, False)
            norm = torch.tensor([1.0 / gh], device="cuda")
            x16, w1t, w2t, b1h, b2h = x.half(), w1.t().contiguous().half(), w2.t().contiguous().half(), b1.half(), b2.half()
            pa, sa, _ = packed.pack(x, m, FF, True, gx, False)

            def fp16_fused():
                h = torch._addmm_activation(b1h, x16, w1t, use_gelu=True)
                return F.layer_norm(torch.addmm(b2h, h, w2t) + x16, (D,))

            def fp16_plain():
                h = F.gelu(torch.mm(x16, w1t) + b1h)
                return F.layer_norm(torch.mm(h, w2t) + b2h + x16, (D,))

            def fp4_unfused():
                a, s, _ = packed.pack(x, m, FF, True, gx, False)
                h = F.gelu(packed.gemm(a, s, pw1, sw1, m, FF, D, gx * g1).float() + b1)
                ph, sh, _ = packed.pack(h, m, D, True, gh, False)
                return F.layer_norm(packed.gemm(ph, sh, pw2, sw2, m, D, FF, gh * g2).float() + b2 + x, (D,))

            def fp4_fused(a=None, s=None):
                if a is None:
                    a, s, _ = packed.pack(x, m, FF, True, gx, False)
                h, sh = act.fused_gemm(a, s, pw1, sw1, norm, b1, m, FF, D, gx * g1)
                return F.layer_norm(packed.gemm(h, sh, pw2, sw2, m, D, FF, gh * g2).float() + b2 + x, (D,))

            variants = {"fp16_fused": fp16_fused, "fp16_plain": fp16_plain, "fp4_unfused": fp4_unfused,
                        "fp4_fused": fp4_fused, "fp4_fused_ln": lambda: fp4_fused(pa, sa)}
            row = {"m": m, "calls": block_calls[m]}
            for name, fn in variants.items():
                out = fn().float()
                row[name] = timed(fn, deadline)
                row[name]["relative_error"] = float((out - reference).norm() / reference.norm())
            rows.append(row)
            print(f"M={m}: " + ", ".join(f"{n} {row[n]['cuda_median_ms']:.4f} ms (err {row[n]['relative_error']:.3f})"
                                         for n in variants), flush=True)
    out = {"kind": "fp4_ffn_block", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
           "gpu": torch.cuda.get_device_name(), "forwards_in_shape_record": forwards, "rows": rows}
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
