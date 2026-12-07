"""Render F12 (results/figures/roofline.{pdf,png}): A5 roofline of the backbone_2d chain convolutions (STATUS 2026-12-04).
One point per (chain, kernel): achieved TFLOP/s against FLOP per DRAM byte, from Nsight Compute (conv kernels only,
duration-weighted). Ceilings are the ones Nsight Compute's percent-of-peak implies (achieved / fraction of peak, median
over chains), so no datasheet number enters. Reads experiments/phase_b/2026-12-03-iiswc/a5-kernel/headless/a5_results.json.
bmq:latest, CPU.  python -m scripts.render_roofline"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A5 = json.loads(Path("experiments/phase_b/2026-12-03-iiswc/a5-kernel/headless/a5_results.json").read_text())["chains"]  # headless rerun (2026-12-07)
KERNELS = (("trt_fp16", "TensorRT FP16", "#94a3b8", "o"), ("trt_int8", "TensorRT INT8", "#475569", "s"),
           ("packed_int8", "our packed INT8", "#eab308", "D"), ("packed_fp4", "our packed FP4", "#d97706", "^"),
           ("cutlass_conv", "CUTLASS 4.9 FP4", "#2563eb", "v"))
pts = {k: [(m["flop_per_byte"], m["tflops"]) for ch in A5.values() for kk, m in ch.items() if kk == k] for k, *_ in KERNELS}
implied = lambda ks: float(np.median([m["tflops"] / m["tensor_pct"] * 100 for ch in A5.values() for k, m in ch.items()
                                      if k in ks]))
peaks = {"FP4": implied(("packed_fp4", "cutlass_conv")), "INT8": implied(("trt_int8", "packed_int8")),
         "FP16": float(np.max([m["tflops"] / m["tensor_pct"] * 100 for ch in A5.values() for k, m in ch.items() if k == "trt_fp16"]))}
bw = float(np.median([m["dram_bytes"] / m["conv_ns"] / m["dram_pct"] * 100 for ch in A5.values() for m in ch.values()
                      if isinstance(m, dict) and "conv_ns" in m]))  # GB/s
fig, ax = plt.subplots(figsize=(3.4, 2.0))
x = np.logspace(1.5, 3.7, 200)
for name, p in peaks.items():
    ax.plot(x, np.minimum(p, bw * x / 1e3), color="#334155", lw=0.7)
    ax.text(p * 1e3 / bw * 0.95, p * 1.04, f"{name} {p:.0f}", ha="right", va="bottom", fontsize=5.6)
for k, label, color, marker in KERNELS:
    xs, ys = zip(*pts[k])
    ax.scatter(xs, ys, s=12, color=color, marker=marker, label=label, edgecolor="white", lw=0.3, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(x[0], x[-1]); ax.set_ylim(40, 1300)
ax.set_xlabel("FLOP per DRAM byte", fontsize=7); ax.set_ylabel("achieved TFLOP/s", fontsize=7)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=5.6, frameon=False, ncol=1, loc="lower left", handletextpad=0.3, columnspacing=0.8)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"results/figures/roofline.{ext}", dpi=200)
print({"peaks_tflops": {k: round(v) for k, v in peaks.items()}, "dram_gbs": round(bw)})
