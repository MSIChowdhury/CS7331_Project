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
    figure, ax = plt.subplots(figsize=(6.5, 4))
    positive, negative = np.zeros(2), np.zeros(2)
    for stage, label in zip((*STAGES, "residual"),
                           ("Pillarize + transfer", "PFN + scatter", "Backbone", "Head + NMS", "Non-additivity residual")):
        values = np.array([summary[t]["stage_marginal_share_pct"][stage] if stage != "residual"
            else 100 * summary[t]["nonadditivity_residual_ms"] / summary[t]["mean_frame_median_ms"]
            for t in ("fp16", "int8")])
        bottom = np.where(values >= 0, positive, negative)
        ax.bar([0, 1], values, bottom=bottom, label=label,
               hatch="//" if stage == "residual" else None)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ax.axhline(0, color="black", linewidth=.6)
    ax.set_xticks([0, 1], ["FP16", "INT8"])
    ax.set_ylabel("Marginal contribution / full latency (%)")
    ax.set_title(f"PointPillars / KITTI — {len(frames)}-frame proposal pilot")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    figure.tight_layout()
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
        "residuals are shown, not normalized away. This is not the full-study F1.")
    captions_path.write_text(yaml.safe_dump(captions, sort_keys=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
