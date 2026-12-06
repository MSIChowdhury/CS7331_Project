"""Render F11 (results/figures/teaser_frame_latency.{pdf,png}), the report's opening figure (approved 2026-12-03):
frame latency of four implementations relative to production FP16, per configuration. Same records as T7a:
experiments/phase_b/2026-11-25-best-baselines/score_x.json ("X3": 2 days x 3 clock-locked sessions x 100 sweep frames,
six variants interleaved per frame). bmq:latest, CPU.
  python -m scripts.render_teaser"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X3 = json.loads(Path("experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_results.json").read_text())["X3h"]  # headless rerun (STATUS 2026-12-06)
CONFIGS = (("pointpillars_kitti", "PointPillars/KITTI"), ("second_kitti", "SECOND"),
           ("pointpillars_nuscenes", "PointPillars/nuScenes"), ("dsvt_kitti", "DSVT"))
VARIANTS = (("fp4_f3", "FP4 fused", "#fdba74", "\\\\\\\\"),
            ("fp16_best", "FP16, same code", "#94a3b8", ""),
            ("fp4_implicit", "FP4 packed (ours)", "#d97706", ""),
            ("int8_best", "INT8 TensorRT", "#475569", "///"))
fig, ax = plt.subplots(figsize=(3.4, 2.35))
h = 0.2
for g, (config, _) in enumerate(CONFIGS):
    ms = X3[config]["frame"]["ms"]
    for i, (k, label, color, hatch) in enumerate(VARIANTS):
        y = g + (i - 1.5) * h
        rel = ms[k] / ms["production_fp16"]
        ax.barh(y, rel, h, color=color, hatch=hatch, edgecolor="white", lw=0.4, label=label if g == 0 else None)
        ax.text(rel, y, f" {ms[k]:.2f}", va="center", fontsize=5.8)
ax.axvline(1.0, color="#334155", lw=0.6, ls=":")
ax.set_yticks(range(len(CONFIGS)), [f"{c[1]}\n(prod. FP16 {X3[c[0]]['frame']['ms']['production_fp16']:.2f} ms)"
                                     for c in CONFIGS], fontsize=6.3)
ax.invert_yaxis()
ax.set_xlim(0.5, 1.22)
ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("frame latency / production FP16 (labels: ms)", fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=5.8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.3, 1.0), columnspacing=0.8, handlelength=1.2)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"results/figures/teaser_frame_latency.{ext}", dpi=200)
print({c: {k: round(X3[c]["frame"]["ms"][k] / X3[c]["frame"]["ms"]["production_fp16"], 3) for k, *_ in VARIANTS}
       for c, _ in CONFIGS})
