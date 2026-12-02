"""Render F9 (results/figures/kernel_categories.{pdf,png}): GPU kernel time per frame by category, mean of the 3
clock-locked Y2 sessions (2026-12-02; X7 repeated). Reads experiments/phase_b/2026-12-02-controlled/score_y.json
("Y2", torch-profiler CUDA kernel time, 20 calls per frame; kinds from
experiments/phase_b/2026-11-24-reviewer-revision/score_e.kind). bmq:latest, CPU.
  python -m scripts.render_kernel_categories"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Y2 = json.loads(Path("experiments/phase_b/2026-12-02-controlled/score_y.json").read_text())["Y2"]["kernels"]
X7 = {c: {v: {"by_kind_ms": d["mean_by_kind_ms"]} for v, d in vs.items()} for c, vs in Y2.items()}
CONFIGS = (("pointpillars_kitti", "PointPillars / KITTI"), ("second_kitti", "SECOND / KITTI"),
           ("pointpillars_nuscenes", "PointPillars / nuScenes"), ("dsvt_kitti", "DSVT / KITTI"))
VARIANTS = (("production_fp16", "Prod. FP16"), ("fp16_best", "Best FP16"), ("int8_best", "Best INT8"),
            ("fp4_implicit", "Packed FP4"))
KINDS = (("trt/cudnn conv", "conv (cuDNN / TensorRT)", "#64748b", ""), ("packed FP4 conv", "conv (packed FP4)", "#f59e0b", ""),
         ("copy/reformat", "copy / reformat", "#38bdf8", "//"), ("elementwise", "elementwise", "#a78bfa", ".."),
         ("other", "other", "#cbd5e1", "xx"))
fig, axes = plt.subplots(4, 1, figsize=(3.4, 4.6), sharex=False)
for ax, (config, title) in zip(axes, CONFIGS):
    for row, (variant, label) in enumerate(VARIANTS):
        left, by = 0.0, X7[config][variant]["by_kind_ms"]
        for kind, name, color, hatch in KINDS:
            w = by.get(kind, 0.0)
            ax.barh(row, w, left=left, color=color, hatch=hatch, edgecolor="white", lw=0.4, label=name)
            left += w
        ax.text(left, row, f" {left:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(VARIANTS)), [v[1] for v in VARIANTS], fontsize=7)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=7.5, loc="left", pad=2)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlim(0, max(sum(X7[config][v]["by_kind_ms"].values()) for v, _ in VARIANTS) * 1.17)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("GPU kernel time per frame (ms)", fontsize=7.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[:len(KINDS)], labels[:len(KINDS)], loc="lower center", ncol=3, fontsize=6.5, frameon=False,
           bbox_to_anchor=(0.5, 0))
fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(f"results/figures/kernel_categories.{ext}", dpi=200)
print({c: {v: round(sum(X7[c][v]["by_kind_ms"].values()), 2) for v, _ in VARIANTS} for c, _ in CONFIGS})
