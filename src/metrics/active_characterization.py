"""Signed ablation summaries and predeclared comparisons; no normalization or invented thresholds."""
import statistics
import math
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS
from src.pipeline.stage_harness import CONDITIONS, STAGES


def validate_rows(rows, frames):
    if len(frames) != len(set(frames)):
        raise ValueError("Duplicate frozen frame IDs")
    frames = set(frames)
    if not 200 <= len(frames) <= 500:
        raise ValueError("Study requires the complete frozen 200–500-frame sweep")
    expected = {(frame, tier, kind, stage) for frame in frames for tier in PRECISIONS for kind, stage in CONDITIONS}
    identities = [(row["frame_id"], row["backbone_precision"], row["measurement"], row["stage"]) for row in rows]
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError("Incomplete, duplicate or mixed sweep conditions; never summarize a partial shard")
    configs = {(row["pipeline"], row["dataset"]) for row in rows}
    if len(configs) != 1:
        raise ValueError("Summarize one pipeline/dataset configuration at a time")
    for row in rows:
        if row["experiment"] != "phase_b_characterization" or int(row["warmup"]) != 10 or int(row["repeats"]) != 100:
            raise ValueError("Smoke or mismatched measurement protocol cannot enter the study")
        latency = float(row["latency_median_ms"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("Nonpositive full/ablated latency is invalid")


def summarize(rows, frames):
    validate_rows(rows, frames)
    indexed = {(r["frame_id"], r["backbone_precision"], r["measurement"], r["stage"]): float(r["latency_median_ms"]) for r in rows}
    summaries = {}
    for tier in PRECISIONS:
        full = statistics.mean(indexed[(frame,tier,"full","full")] for frame in frames)
        marginal = {stage: statistics.mean(indexed[(frame,tier,"full","full")] -
                    indexed[(frame,tier,"ablation",stage)] for frame in frames) for stage in STAGES}
        nms = statistics.mean(indexed[(frame,tier,"isolated","nms")] for frame in frames)
        summaries[tier] = {"full_mean_frame_median_ms": full, "marginal_ms": marginal,
                          "marginal_share_pct": {stage:100*value/full for stage,value in marginal.items()},
                          "nonadditivity_residual_ms":full-sum(marginal.values()),
                          "nms_isolated_ms": nms, "nms_share_pct":100*nms/full,
                          "bottleneck":max(marginal,key=marginal.get)}
    base = summaries["fp16"]
    f = base["marginal_ms"]["backbone"] / base["full_mean_frame_median_ms"]
    for tier, value in summaries.items():
        actual = base["full_mean_frame_median_ms"] / value["full_mean_frame_median_ms"]
        backbone = value["marginal_ms"]["backbone"]
        valid_model = 0 < f < 1 and backbone > 0
        predicted = 1 / (1 - f + backbone / base["full_mean_frame_median_ms"]) if valid_model else None
        value.update(measured_speedup=actual, amdahl_predicted_speedup=predicted,
                     amdahl_gap_pct=100*(predicted-actual)/predicted if predicted else None,
                     amdahl_valid=valid_model)
    values = list(summaries.values())
    variation = (max(v["nms_isolated_ms"] for v in values)-min(v["nms_isolated_ms"] for v in values))/statistics.mean(v["nms_isolated_ms"] for v in values)
    observations = {
        "E1":{"gap_at_fp4_pct":summaries["fp4"]["amdahl_gap_pct"],
              "confirmed":summaries["fp4"]["amdahl_gap_pct"] > 15 if summaries["fp4"]["amdahl_valid"] else None,
              "threshold":"Amdahl gap >15% at FP4"},
        "E2":{"fp16":base["bottleneck"],"fp4":summaries["fp4"]["bottleneck"],
              "confirmed":base["bottleneck"]!=summaries["fp4"]["bottleneck"]},
        "E3":{"nms_range_over_mean":variation,"absolute_latency_varies_less_than_10pct":variation<.1,
              "fp4_minus_fp16_share_pp":summaries["fp4"]["nms_share_pct"]-base["nms_share_pct"],
              "confirmed":None,
              "limitation":"Existing methodology does not quantify 'share rises materially'; report the measured change without inventing a post-hoc cutoff."}}
    return {"pipeline":rows[0]["pipeline"],"dataset":rows[0]["dataset"],"frames":len(set(frames)),
            "tiers":summaries,"observations":observations,"review_required":True,
            "cross_config_consistency":"E4 requires all four complete measured configurations"}
