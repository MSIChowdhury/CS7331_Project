"""Render F13 (results/figures/precision_pareto.{pdf,png}): B2 latency against accuracy per configuration (STATUS
2026-12-04). Points: fp16_best, int8_best, packed FP4 (fp4_implicit) and packed FP4 with one layer group in FP16, frame
latency from the B2 sessions (20 frames, same session per configuration), full-validation accuracy (KITTI Car AP_R11
moderate, nuScenes mAP). Reads experiments/phase_b/2026-12-03-iiswc/b2-mixed/b2_results.json. bmq:latest, CPU.
  python -m scripts.render_pareto"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "experiments/phase_b/2026-12-03-iiswc/b2-mixed/b2_results.json"  # or 2026-12-07-open/frontier_results.json
B2 = json.loads(Path(SRC).read_text())["configs"]
CONFIGS = (("pointpillars_kitti", "PointPillars/KITTI"), ("second_kitti", "SECOND"),
           ("pointpillars_nuscenes", "PointPillars/nuScenes"), ("dsvt_kitti", "DSVT"))
SHORT = {"backbone_2d.blocks.0": "b0", "backbone_2d.blocks.1": "b1", "backbone_2d.blocks.2": "b2",
         "backbone_2d.deblocks": "up", "backbone_3d": "3d", "backbone_3d.conv_input+backbone_3d.conv1": "3d-in"}
fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.4))
for ax, (c, title) in zip(axes.flat, CONFIGS):
    r = B2[c]
    for key, label, color, marker in (("fp16_best", "TensorRT FP16", "#94a3b8", "o"), ("int8_best", "TensorRT INT8", "#475569", "s"),
                                      ("fp4_implicit", "packed FP4", "#d97706", "^")):
        ax.scatter(r[key]["frame_ms"], r[key]["accuracy"], s=16, color=color, marker=marker, label=label, zorder=3)
    for g, p in r["groups"].items():
        if p["frame_ms"] is None:  # DSVT backbone_3d: accuracy only (no gated latency)
            continue
        ax.scatter(p["frame_ms"], p["accuracy"], s=10, color="#fcd34d", marker="^", edgecolor="#d97706", lw=0.4,
                   label="FP4, one group FP16" if g == next(iter(r["groups"])) else None, zorder=2)
        ax.annotate(SHORT.get(g, g), (p["frame_ms"], p["accuracy"]), fontsize=4.8, xytext=(2, 1), textcoords="offset points")
    ax.set_title(title, fontsize=6.5, pad=2)
    ax.tick_params(labelsize=5.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[1, 0].set_xlabel("frame latency (ms)", fontsize=6); axes[1, 1].set_xlabel("frame latency (ms)", fontsize=6)
axes[0, 0].set_ylabel("Car AP$_{R11}$", fontsize=6); axes[1, 0].set_ylabel("mAP", fontsize=6)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=5.5, frameon=False, ncol=4, loc="upper center", handletextpad=0.2, columnspacing=0.6)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
for ext in ("pdf", "png"):
    fig.savefig(f"results/figures/precision_pareto.{ext}", dpi=200)
print({c: {k: (round(B2[c][k]["frame_ms"], 3), round(B2[c][k]["accuracy"], 2)) for k in ("fp16_best", "int8_best", "fp4_implicit")}
       for c, _ in CONFIGS})
