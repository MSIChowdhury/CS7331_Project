"""A1 (pre-registered 2026-11-22): per distinct dense conv shape of the 4 backbones (shapes.json), CUDA-event median of
100 calls after 10 warmups, core-pinned, bmq:sparse-int8:
  cudnn_fp16   F.conv2d FP16 channels_last with bias (cudnn.benchmark on; ReLU not included, favouring the baseline)
  fp4_chain    implicit FP4 conv, packed NHWC in -> bias/ReLU -> quantize-on-store packed out (a chain-internal conv)
  fp4_to_nchw  same, FP32 NCHW out (a block's last conv)
A1 holds if fp4_chain < cudnn_fp16 on >= half of the shapes with output width >= 128.
  python experiments/phase_b/2026-11-22-implicit-conv/bench.py"""
import json
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F
from src.pipeline.implicit_conv import geometry, load

torch.backends.cudnn.benchmark = True
HERE = Path(__file__).parent
ext = load()


def timed(fn):
    for _ in range(10):
        fn()
    times = []
    for _ in range(100):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


shapes = {}
for config, calls in json.loads((HERE / "shapes.json").read_text()).items():
    for c in calls:
        if c["kernel"] != [3, 3]:
            continue  # the 2x2 nuScenes downsample is not a 3x3 block conv
        n, cin, hp, wp = c["input"]
        pad = 1 if c["padding"] == [0, 0] else 0  # blocks pre-pad with ZeroPad2d(1) before a padding-0 first conv
        h, w = hp - 2 * pad, wp - 2 * pad
        key = (cin, h, w, c["cout"], c["stride"][0])
        shapes.setdefault(key, []).append(config)
rows = []
with torch.inference_mode():
    for (cin, h, w, cout, s), configs in sorted(shapes.items()):
        x = torch.relu(torch.randn(1, cin, h, w, device="cuda"))
        wt = torch.randn(cout, cin, 3, 3, device="cuda") * 0.05
        bias = torch.randn(cout, device="cuda") * 0.1
        xh = x.half().to(memory_format=torch.channels_last); wh = wt.half().to(memory_format=torch.channels_last)
        bh = bias.half()
        ag, wg = float(x.abs().max()) / 2688, float(wt.abs().max()) / 2688
        ab, asc = ext.quantize_nchw(x.contiguous(), ag, torch.empty(0, device="cuda"))
        wb, wsc = ext.quantize_rows(wt.permute(0, 2, 3, 1).reshape(cout, -1).contiguous(), wg)
        geo = geometry(1, h, w, cin, cout, 3, 3, s, s, 1, 1)
        row = {"cin": cin, "h": h, "w": w, "cout": cout, "stride": s, "configs": sorted(set(configs)),
               "calls_per_frame": len(configs),
               "cudnn_fp16_ms": timed(lambda: F.conv2d(xh, wh, bh, stride=s, padding=1)),
               "fp4_chain_ms": timed(lambda: ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.02, False, torch.empty(0, device="cuda"))),
               "fp4_to_nchw_ms": timed(lambda: ext.conv(ab, asc, wb, wsc, bias, geo, ag * wg, True, 0.0, True, torch.empty(0, device="cuda"))),
               "quantize_nchw_ms": timed(lambda: ext.quantize_nchw(x.contiguous(), ag, torch.empty(0, device="cuda")))}
        row["speedup_chain"] = row["cudnn_fp16_ms"] / row["fp4_chain_ms"]
        flops = 2 * cin * 9 * cout * ((h - 1) // s + 1) * ((w - 1) // s + 1)
        row["fp4_chain_tflops"] = flops / row["fp4_chain_ms"] / 1e9
        rows.append(row)
        print(f"cin {cin:3d} {h:3d}x{w:3d} -> {cout:3d} s{s}  cudnn {row['cudnn_fp16_ms']:.3f}  fp4 chain "
              f"{row['fp4_chain_ms']:.3f} ({row['speedup_chain']:.2f}x, {row['fp4_chain_tflops']:.0f} TF/s)  to-nchw "
              f"{row['fp4_to_nchw_ms']:.3f}  quantize {row['quantize_nchw_ms']:.3f}  {row['configs']}", flush=True)
wide = [r for r in rows if r["cout"] >= 128]
wins = sum(r["fp4_chain_ms"] < r["cudnn_fp16_ms"] for r in wide)
summary = {"shapes": len(rows), "wide_shapes": len(wide), "wide_wins": wins, "A1_holds": wins * 2 >= len(wide),
           "all_wins": sum(r["fp4_chain_ms"] < r["cudnn_fp16_ms"] for r in rows)}
print(json.dumps(summary), flush=True)
(HERE / "bench.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2) + "\n")
