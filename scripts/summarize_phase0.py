"""Summarize completed real pilot rows; never normalize away ablation residuals."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

STAGES = ("pillarize", "pfn", "backbone", "head_nms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    metadata = json.loads((args.run / "metadata.json").read_text())
    if metadata["smoke"]:
        raise ValueError("Smoke checks cannot produce proposal results")
    with (args.run / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    frames = sorted({r["frame_id"] for r in rows})
    if not 50 <= len(frames) <= 100:
        raise ValueError("Pilot incomplete: expected 50–100 validation frames")
    index = {(r["frame_id"], r["backbone_precision"], r["measurement"], r["stage"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate measurement rows")
    if any(int(r["repeats"]) != 100 or int(r["warmup"]) != 10 for r in rows):
        raise ValueError("Pilot measurement protocol mismatch")
    with (args.run / "samples.csv").open() as stream:
        full_samples = [r for r in csv.DictReader(stream) if r["measurement"] == "full"]
    summary = {}
    for tier in ("fp16", "int8"):
        full = [float(index[f, tier, "full", "full"]["latency_median_ms"]) for f in frames]
        mean_full = statistics.mean(full)
        stage_ms = {stage: statistics.mean(
            full[i] - float(index[f, tier, "ablation", stage]["latency_median_ms"])
            for i, f in enumerate(frames)) for stage in STAGES}
        nms = statistics.mean(float(index[f, tier, "isolated", "nms"]["latency_median_ms"]) for f in frames)
        pooled = [float(r["wall_ms"]) for r in full_samples if r["precision"] == tier]
        if len(pooled) != len(frames) * 100:
            raise ValueError(f"Incomplete raw full-pipeline samples for {tier}")
        summary[tier] = dict(mean_frame_median_ms=mean_full, stage_marginal_ms=stage_ms,
            full_latency_median_ms=float(np.median(pooled)),
            full_latency_p95_ms=float(np.percentile(pooled, 95)),
            stage_marginal_share_pct={s: 100 * v / mean_full for s, v in stage_ms.items()},
            nonadditivity_residual_ms=mean_full - sum(stage_ms.values()),
            isolated_postprocessing_ms=nms,
            pillarize_plus_postprocessing_share_pct=100 * (stage_ms["pillarize"] + nms) / mean_full)
    summary["frames"] = len(frames)
    summary["compute"] = json.loads((args.run / "compute_estimate.json").read_text())
    summary["notes"] = ["Stage values are means of paired per-frame median differences.",
        "Isolated postprocessing includes filtering and NMS; not pure NMS kernel time.",
        "Ablation differences need not sum to full latency; signed residual is shown."]
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.run / "stage_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["precision", "stage", "marginal_ms", "share_pct"])
        for tier in ("fp16", "int8"):
            for stage in STAGES:
                writer.writerow([tier, stage, summary[tier]["stage_marginal_ms"][stage],
                                 summary[tier]["stage_marginal_share_pct"][stage]])
    args.figures.mkdir(parents=True, exist_ok=True)
    # Designed at the proposal's actual full-column size, not shrunk from a
    # standalone chart. Keep the share scale honest and label small changes.
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    figure, (ax, callouts) = plt.subplots(
        1, 2, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1.8, 1]})
    figure.subplots_adjust(left=.085, right=.99, top=.87, bottom=.32, wspace=.25)
    positive, negative = np.zeros(2), np.zeros(2)
    colors = ("#24618a", "#e6ad32", "#31834b", "#ae4649", "#777777")
    for stage, label, color in zip((*STAGES, "residual"),
                           ("Preprocess + transfer", "PFN + scatter", "Backbone", "Head + NMS", "Residual"), colors):
        values = np.array([summary[t]["stage_marginal_share_pct"][stage] if stage != "residual"
            else 100 * summary[t]["nonadditivity_residual_ms"] / summary[t]["mean_frame_median_ms"]
            for t in ("fp16", "int8")])
        bottom = np.where(values >= 0, positive, negative)
        ax.barh([1, 0], values, left=bottom, height=.55, color=color,
                label=label if stage != "residual" else "_nolegend_",
                hatch="////" if stage == "residual" else None)
        if stage != "residual":
            for row, left, value in zip([1, 0], bottom, values):
                ax.text(left + value / 2, row, f"{value:.1f}", ha="center",
                        va="center", fontsize=9,
                        color="#222222" if stage == "pfn" else "white")
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ax.axvline(0, color="black", linewidth=.6)
    ax.set_yticks([1, 0], ["FP16", "INT8"])
    ax.set_xlim(-2.5, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Marginal stage share (%)", fontsize=10)
    ax.set_title("Preprocessing remains dominant", fontsize=11, loc="left", pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-.06, -.40), ncol=2,
              frameon=False, fontsize=9, columnspacing=1, handlelength=1)
    callouts.axis("off")
    baseline, quantized = summary["fp16"], summary["int8"]
    backbone_drop = 100 * (1 - quantized["stage_marginal_ms"]["backbone"] /
                          baseline["stage_marginal_ms"]["backbone"])
    total_drop = 100 * (1 - quantized["full_latency_median_ms"] /
                       baseline["full_latency_median_ms"])
    callouts.text(0, 1.05, "FP16 → INT8", fontsize=11, weight="bold")
    callouts.text(0, .78, f"{backbone_drop:.1f}% lower backbone time", fontsize=11,
                  color=colors[2], weight="bold")
    callouts.text(0, .59, f'{baseline["stage_marginal_ms"]["backbone"]:.3f} → '
                  f'{quantized["stage_marginal_ms"]["backbone"]:.3f} ms (marginal)', fontsize=9)
    callouts.text(0, .24, f"{total_drop:.1f}% lower total latency", fontsize=11,
                  weight="bold")
    callouts.text(0, .05, f'{baseline["full_latency_median_ms"]:.3f} → '
                  f'{quantized["full_latency_median_ms"]:.3f} ms (median)', fontsize=9)
    for suffix in ("pdf", "png"):
        figure.savefig(args.figures / f"pilot_stage_share.{suffix}", dpi=180, bbox_inches="tight")
    captions_path = args.figures / "captions.yaml"
    captions = yaml.safe_load(captions_path.read_text()) if captions_path.exists() else {}
    captions = captions or {}
    captions["pilot_stage_share"] = (
        f"Proposal-only PointPillars/KITTI pilot, {len(frames)} fixed validation frames, "
        "10 warmups and 100 repeats. Both backbone tiers use TensorRT; other stages "
        "retain fixed precision/settings. Contributions are means of paired full-minus-ablated "
        "per-frame median wall times divided by mean full time. Signed non-additivity "
        "residuals are shown left of zero, not normalized away. Segment labels give percentages; "
        "backbone callout uses marginal cost, while total latency uses pooled median. "
        "No bottleneck identity change was observed. This is not the full-study F1.")
    captions_path.write_text(yaml.safe_dump(captions, sort_keys=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
