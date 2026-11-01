"""Phase B summaries with per-family matched FP16 references (decision D1, A5 2026-11-01).

active_characterization.summarize compares every tier with the configuration's own FP16 cell and cannot hold
the matched FP16 baseline runs. Here each tier is compared with the FP16 of its own backend family (the own
FP16 cell when the tier has no separate matched baseline), with the same formulas: per-frame medians averaged
over the frozen sweep, signed ablation marginals, Amdahl prediction from the reference's backbone fraction,
argmax-marginal bottleneck, isolated NMS. As A5 requires, every tier also reports the production view (own FP16
cell) and the matched/production FP16 ratio. Thresholds are the pre-declared ones; nothing is normalized.
"""
import math
import statistics
from src.pipeline.active_scope import ACTIVE_PRECISIONS
from src.pipeline.stage_harness import CONDITIONS, STAGES


def validate_group(rows, frames, label):
    frames = set(frames)
    expected = {(frame, kind, stage) for frame in frames for kind, stage in CONDITIONS}
    identities = [(r["frame_id"], r["measurement"], r["stage"]) for r in rows]
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError("Incomplete, duplicate or mixed sweep conditions for " + label)
    for row in rows:
        if row["experiment"] != "phase_b_characterization" or int(row["warmup"]) != 10 or int(row["repeats"]) != 100:
            raise ValueError("Smoke or mismatched measurement protocol cannot enter the study")
        latency = float(row["latency_median_ms"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("Nonpositive full/ablated latency is invalid")


def tier_summary(rows, frames):
    indexed = {(r["frame_id"], r["measurement"], r["stage"]): float(r["latency_median_ms"]) for r in rows}
    full = statistics.mean(indexed[(f, "full", "full")] for f in frames)
    marginal = {s: statistics.mean(indexed[(f, "full", "full")] - indexed[(f, "ablation", s)] for f in frames)
                for s in STAGES}
    nms = statistics.mean(indexed[(f, "isolated", "nms")] for f in frames)
    return {"full_mean_frame_median_ms": full, "marginal_ms": marginal,
            "marginal_share_pct": {s: 100 * v / full for s, v in marginal.items()},
            "nonadditivity_residual_ms": full - sum(marginal.values()),
            "nms_isolated_ms": nms, "nms_share_pct": 100 * nms / full,
            "bottleneck": max(marginal, key=marginal.get)}


def amdahl(reference, value):
    f = reference["marginal_ms"]["backbone"] / reference["full_mean_frame_median_ms"]
    backbone = value["marginal_ms"]["backbone"]
    valid = 0 < f < 1 and backbone > 0
    predicted = 1 / (1 - f + backbone / reference["full_mean_frame_median_ms"]) if valid else None
    actual = reference["full_mean_frame_median_ms"] / value["full_mean_frame_median_ms"]
    return {"backbone_fraction": f, "measured_speedup": actual, "amdahl_predicted_speedup": predicted,
            "amdahl_gap_pct": 100 * (predicted - actual) / predicted if predicted else None, "amdahl_valid": valid}


def summarize(cells, baselines, frames):
    """cells: {tier: rows}; baselines: {tier: rows} for tiers whose matched FP16 is a separate family run."""
    if len(frames) != len(set(frames)) or not 200 <= len(set(frames)) <= 500:
        raise ValueError("Study requires the complete frozen 200–500-frame sweep")
    if set(cells) != set(ACTIVE_PRECISIONS) or not set(baselines) <= set(ACTIVE_PRECISIONS) - {"fp16"}:
        raise ValueError("Five cells and only non-FP16 matched baselines are summarized")
    configs = {(r["pipeline"], r["dataset"]) for rows in [*cells.values(), *baselines.values()] for r in rows}
    if len(configs) != 1:
        raise ValueError("Summarize one pipeline/dataset configuration at a time")
    for tier, rows in cells.items():
        validate_group(rows, frames, tier)
        if any(r["backbone_precision"] != tier for r in rows):
            raise ValueError("Cell rows carry another tier: " + tier)
    for tier, rows in baselines.items():
        validate_group(rows, frames, "matched FP16 for " + tier)
        if any(r["backbone_precision"] != "fp16" for r in rows):
            raise ValueError("Matched baseline rows must be FP16")
    tiers = {tier: tier_summary(rows, frames) for tier, rows in cells.items()}
    references = {tier: tier_summary(rows, frames) for tier, rows in baselines.items()}
    production = tiers["fp16"]
    for tier, value in tiers.items():
        reference = references.get(tier, production)
        value["matched_fp16"] = "separate family baseline" if tier in references else "own FP16 cell"
        value["matched_fp16_summary"] = references.get(tier)
        value["versus_matched_fp16"] = amdahl(reference, value)
        value["versus_production_fp16"] = amdahl(production, value)
        value["matched_over_production_fp16"] = reference["full_mean_frame_median_ms"] / production["full_mean_frame_median_ms"]
    fp4, fp4_reference = tiers["fp4"], references.get("fp4", production)
    nms = [v["nms_isolated_ms"] for v in tiers.values()]
    variation = (max(nms) - min(nms)) / statistics.mean(nms)
    gap = fp4["versus_matched_fp16"]
    observations = {
        "E1": {"gap_at_fp4_pct": gap["amdahl_gap_pct"],
               "confirmed": gap["amdahl_gap_pct"] > 15 if gap["amdahl_valid"] else None,
               "threshold": "Amdahl gap >15% at FP4", "reference": "matched FP16 (D1)",
               "production_view_gap_at_fp4_pct": fp4["versus_production_fp16"]["amdahl_gap_pct"]},
        "E2": {"fp16": fp4_reference["bottleneck"], "fp4": fp4["bottleneck"],
               "confirmed": fp4_reference["bottleneck"] != fp4["bottleneck"], "reference": "matched FP16 (D1)",
               "production_fp16": production["bottleneck"]},
        "E3": {"nms_range_over_mean": variation, "absolute_latency_varies_less_than_10pct": variation < .1,
               "fp4_minus_fp16_share_pp": fp4["nms_share_pct"] - fp4_reference["nms_share_pct"],
               "production_view_fp4_minus_fp16_share_pp": fp4["nms_share_pct"] - production["nms_share_pct"],
               "confirmed": None, "scope": "NMS range over the five tier cells",
               "limitation": "Existing methodology does not quantify 'share rises materially'; report the "
                             "measured change without inventing a post-hoc cutoff."}}
    return {"pipeline": next(iter(configs))[0], "dataset": next(iter(configs))[1], "frames": len(set(frames)),
            "tiers": tiers, "matched_fp16_baselines": references, "observations": observations,
            "review_required": True, "cross_config_consistency": "E4 requires all four complete measured configurations"}
