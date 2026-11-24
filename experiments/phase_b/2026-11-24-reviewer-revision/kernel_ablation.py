"""K-ABL (registered 2026-11-24, STATUS): per-shape attribution of the packed NVFP4 convolution. bmq:sparse-int8, GPU.

For each of the 20 distinct 3x3 backbone conv shapes (implicit-conv/shapes.json), CUDA-event median of 100 calls after
10 warmups, core 2, TF32 off:
  pc_chain          packed in -> conv -> epilogue packs the output (a chain-internal conv; the design)
  pc_chain_s2/_s4   the same kernel built with a 2- or 4-stage copy pipeline (default 3)
  pc_plus_fp32      as pc_chain, and also stores the FP32 NCHW output (cost of the FP32 store alone)
  pc_fp32_pack      packed in -> conv -> FP32 NCHW out, then a separate packing pass (what keeping activations packed
                    between layers removes)
  pc_fp32           packed in -> conv -> FP32 NCHW out only (a chain's last conv)
  explicit_fp32     explicit im2col (F.unfold) of FP32 activations -> pinned packer -> pinned CUTLASS FP4 GEMM (BF16 out):
                    operand construction instead of implicit addressing
  explicit_fp16     the same from FP16 activations with the 2-byte packer (pack16)
  cudnn_fp16        F.conv2d FP16 channels-last + bias, cudnn.benchmark (exhaustive algorithm search per shape)
  trt_fp16          TensorRT 10.9 engine of conv + bias + ReLU in FP16, best of channels-last (HWC8) and linear I/O
  python experiments/phase_b/2026-11-24-reviewer-revision/kernel_ablation.py --output DIR
  python ... --traffic VARIANT --shape I   (one variant on shape I, 20 calls, for Nsight Compute DRAM-byte capture)"""
import argparse
import json
import os
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F
from src.pipeline import implicit_conv as ic

HERE = Path(__file__).parent
SHAPES = HERE.parent / "2026-11-22-implicit-conv" / "shapes.json"
EMPTY = None


def shapes():
    out = {}
    for config, calls in json.loads(SHAPES.read_text()).items():
        for c in calls:
            if c["kernel"] != [3, 3]:
                continue
            n, cin, hp, wp = c["input"]
            pad = 1 if c["padding"] == [0, 0] else 0
            out.setdefault((cin, hp - 2 * pad, wp - 2 * pad, c["cout"], c["stride"][0]), []).append(config)
    return sorted(out.items())


def timed(fn, warm=10, reps=100):
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def stage_variant(stages):
    """The implicit extension built with -DBMQ_STAGES=stages in its own cache directory."""
    from torch.utils.cpp_extension import load as build
    from src.pipeline import matrix_lowering as w2
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    Path(ic.CACHE).parent.joinpath(f"nvfp4_implicit_s{stages}").mkdir(parents=True, exist_ok=True)
    return build(name=f"bmq_nvfp4_implicit_sm120_s{stages}",
                 sources=[str(w2.NATIVE / "nvfp4_implicit.cpp"), str(w2.NATIVE / "nvfp4_implicit.cu")],
                 build_directory=str(Path(ic.CACHE).parent / f"nvfp4_implicit_s{stages}"),
                 extra_include_paths=["/opt/cutlass/include"], extra_cflags=["-O2"],
                 extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_120a,code=sm_120a",
                                    "-lineinfo", f"-DBMQ_STAGES={stages}"], verbose=False)


def pack16_ext():
    from torch.utils.cpp_extension import load as build
    from src.pipeline import matrix_lowering as w2
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    Path(ic.CACHE).parent.joinpath("nvfp4_pack16").mkdir(parents=True, exist_ok=True)
    return build(name="bmq_nvfp4_pack16_sm120",
                 sources=[str(w2.NATIVE / "nvfp4_pack16.cpp"), str(w2.NATIVE / "nvfp4_pack16.cu")],
                 build_directory=str(Path(ic.CACHE).parent / "nvfp4_pack16"),
                 extra_include_paths=["/opt/cutlass/include", "/opt/cutlass/tools/util/include",
                                      "/opt/cutlass/examples/common", "/opt/cutlass/examples/79_blackwell_geforce_gemm"],
                 extra_cflags=["-O2"], extra_cuda_cflags=["-O2", "--expt-relaxed-constexpr",
                                                          "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
                 verbose=False)


def trt_engine(cin, h, w, cout, s, wt, bias, fmt):
    import numpy as np
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    x = net.add_input("x", trt.float16, (1, cin, h, w))
    conv = net.add_convolution_nd(x, cout, (3, 3), trt.Weights(wt.half().cpu().numpy()),
                                  trt.Weights(bias.half().cpu().numpy()))
    conv.stride_nd, conv.padding_nd = (s, s), (1, 1)
    y = net.add_activation(conv.get_output(0), trt.ActivationType.RELU).get_output(0)
    y.dtype = trt.float16
    net.mark_output(y)
    f = trt.TensorFormat.HWC8 if fmt == "hwc8" else trt.TensorFormat.LINEAR
    x.allowed_formats = 1 << int(f); y.allowed_formats = 1 << int(f)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    engine = trt.Runtime(logger).deserialize_cuda_engine(builder.build_serialized_network(net, config))
    context = engine.create_execution_context()
    ho, wo = (h - 1) // s + 1, (w - 1) // s + 1
    xin = torch.zeros(1 * cin * h * w + 64, device="cuda", dtype=torch.float16)
    yout = torch.zeros(1 * cout * ho * wo + 64, device="cuda", dtype=torch.float16)
    context.set_tensor_address("x", xin.data_ptr()); context.set_tensor_address(y.name, yout.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    return (engine, context, xin, yout), (lambda: context.execute_async_v3(stream))


def build_calls(cin, h, w, cout, s, exts):
    ext, s2, s4, packed, p16 = exts
    x = torch.relu(torch.randn(1, cin, h, w, device="cuda"))
    wt = torch.randn(cout, cin, 3, 3, device="cuda") * 0.05
    bias = torch.randn(cout, device="cuda") * 0.1
    xh = x.half().to(memory_format=torch.channels_last); wh = wt.half().to(memory_format=torch.channels_last)
    bh = bias.half()
    empty = torch.empty(0, device="cuda")
    ag, wg = float(x.abs().max()) / 2688, float(wt.abs().max()) / 2688
    ab, asc = ext.quantize_nchw(x.contiguous(), ag, empty)
    wb, wsc = ext.quantize_rows(wt.permute(0, 2, 3, 1).reshape(cout, -1).contiguous(), wg)
    geo = ic.geometry(1, h, w, cin, cout, 3, 3, s, s, 1, 1)
    out32 = ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.0, True, empty)[0]
    # explicit operand path: K order (c, kh, kw) as the pinned lowering; weights packed once for the pinned GEMM
    ho, wo = (h - 1) // s + 1, (w - 1) // s + 1
    m, k = ho * wo, cin * 9
    w2d = wt.reshape(cout, k).contiguous()
    pw, sw, _ = packed.pack(w2d, m, cout, False, wg, False)
    xc = x.contiguous()

    def explicit(fp16):
        cols = F.unfold(xc.half() if fp16 else xc, 3, padding=1, stride=s)[0].t().contiguous()
        pa, sa = (p16.pack16(cols, m, cout, ag) if fp16 else packed.pack(cols, m, cout, True, ag, False)[:2])
        return packed.gemm(pa, sa, pw, sw, m, cout, k, ag * wg)
    calls = {
        "pc_chain": lambda: ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.02, False, empty),
        "pc_chain_s2": lambda: s2.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.02, False, empty),
        "pc_chain_s4": lambda: s4.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.02, False, empty),
        "pc_plus_fp32": lambda: ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.02, True, empty),
        "pc_fp32_pack": lambda: ext.quantize_nchw(ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.0, True,
                                                           empty)[0], 0.02, empty),
        "pc_fp32": lambda: ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.0, True, empty),
        "explicit_fp32": lambda: explicit(False),
        "explicit_fp16": lambda: explicit(True),
        "cudnn_fp16": lambda: F.conv2d(xh, wh, bh, stride=s, padding=1),
    }
    keep = []
    for fmt in ("hwc8", "linear"):
        try:
            handles, fn = trt_engine(cin, h, w, cout, s, wt, bias, fmt)
            keep.append(handles); calls[f"trt_fp16_{fmt}"] = fn
        except Exception as error:  # a format the builder cannot honour is reported, not fatal
            print(f"  trt {fmt} unavailable: {type(error).__name__}: {error}", flush=True)
    return calls, keep, out32


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path); p.add_argument("--traffic"); p.add_argument("--shape", type=int)
    args = p.parse_args()
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    from src.pipeline.fast_lowering import load_cached_fp4
    exts = (ic.load(), stage_variant(2), stage_variant(4), load_cached_fp4(), pack16_ext())
    all_shapes = shapes()
    with torch.inference_mode():
        if args.traffic:  # Nsight Compute capture of one variant on one shape
            (cin, h, w, cout, s), _ = all_shapes[args.shape]
            calls, keep, _ = build_calls(cin, h, w, cout, s, exts)
            for _ in range(5):
                calls[args.traffic]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            calls[args.traffic]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        args.output.mkdir(parents=True, exist_ok=False)
        rows = []
        for i, ((cin, h, w, cout, s), configs) in enumerate(all_shapes):
            calls, keep, _ = build_calls(cin, h, w, cout, s, exts)
            row = {"index": i, "cin": cin, "h": h, "w": w, "cout": cout, "stride": s, "configs": sorted(set(configs)),
                   "calls_per_frame": len(configs)}
            row.update({f"{name}_ms": timed(fn) for name, fn in calls.items()})
            trt = [row[k] for k in ("trt_fp16_hwc8_ms", "trt_fp16_linear_ms") if k in row]
            row["trt_fp16_best_ms"] = min(trt) if trt else None
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            del calls, keep
            torch.cuda.empty_cache()
        (args.output / "kernel_ablation.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
