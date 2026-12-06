"""Render F10 (results/figures/kernel_design.{pdf,png}): backbone_2d chain time with four kernels, Y1b (2026-12-02):
TensorRT FP16 and INT8 engines against our packed INT8 and packed FP4 implicit-GEMM convolutions (same tile design).
Mean of 3 clock-locked runs, each the sum over eligible chains of the median of 100 calls. Reads
experiments/phase_b/2026-12-02-controlled/score_y.json ("Y1b"). bmq:latest, CPU.
  python -m scripts.render_kernel_design"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Y1B = json.loads(Path("experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_results.json").read_text())["Y1b"]  # headless rerun (STATUS 2026-12-06)
CONFIGS = (("pointpillars_kitti", "PointPillars/KITTI"), ("second_kitti", "SECOND"),
           ("pointpillars_nuscenes", "PointPillars/nuScenes"), ("dsvt_kitti", "DSVT"))
KERNELS = (("trt_fp16", "TensorRT FP16", "#94a3b8", ""), ("trt_int8", "TensorRT INT8", "#475569", "///"),
           ("packed_int8", "our packed INT8", "#fcd34d", "///"), ("packed_fp4", "our packed FP4", "#d97706", ""))
fig, ax = plt.subplots(figsize=(3.4, 2.3))
h = 0.2
for g, (config, _) in enumerate(CONFIGS):
    tot = Y1B[config]["total_ms"]
    for i, (k, label, color, hatch) in enumerate(KERNELS):
        y = g + (i - 1.5) * h
        rel = tot[k] / tot["trt_fp16"]
        ax.barh(y, rel, h, color=color, hatch=hatch, edgecolor="white", lw=0.4, label=label if g == 0 else None)
        ax.text(rel, y, f" {tot[k]:.2f}", va="center", fontsize=5.8)
ax.axvline(1.0, color="#334155", lw=0.6, ls=":")
ax.set_yticks(range(len(CONFIGS)), [c[1] for c in CONFIGS], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 1.45)
ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("relative to TensorRT FP16 (labels: ms)", fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.4)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"results/figures/kernel_design.{ext}", dpi=200)
print({c: {k: round(v, 3) for k, v in Y1B[c]["total_ms"].items()} for c, _ in CONFIGS})
