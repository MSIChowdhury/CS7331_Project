"""E4 compares the predeclared per-config verdicts across the three named contrasts and refuses incomplete input."""
import pytest
from scripts.synthesize_e4 import CONFIGS, synthesize


def summary(e1=False, e2=False, flat=True):
    tier = {"marginal_share_pct": {"backbone": 20.0}, "versus_matched_fp16": {"measured_speedup": 1.0},
            "versus_production_fp16": {"measured_speedup": 1.0}, "matched_over_production_fp16": 1.0,
            "matched_fp16": "own FP16 cell"}
    return {"kind": "phase_b_matched_characterization_summary", "frames": 200,
            "tiers": {t: dict(tier) for t in ("fp16", "bf16", "fp8", "int8", "fp4")},
            "observations": {
                "E1": {"confirmed": e1, "gap_at_fp4_pct": 1.0, "production_view_gap_at_fp4_pct": 1.0},
                "E2": {"confirmed": e2, "fp16": "backbone", "fp4": "head_nms" if e2 else "backbone",
                       "production_fp16": "backbone"},
                "E3": {"absolute_latency_varies_less_than_10pct": flat, "nms_range_over_mean": 0.05,
                       "fp4_minus_fp16_share_pp": 1.0, "production_view_fp4_minus_fp16_share_pp": 1.0,
                       "confirmed": None}}}


def test_contrasts_report_each_verdict():
    summaries = {c: summary() for c in CONFIGS}
    summaries["dsvt_kitti"] = summary(e2=True)
    result = synthesize(summaries)
    assert result["contrasts"]["architecture_class"]["E2"]["same_verdict"] is False
    assert result["contrasts"]["cnn_density"]["E2"]["same_verdict"] is True
    assert result["all_four_same"] == {"E1": True, "E2": False, "E3_latency_flat": True}


def test_missing_configuration_is_refused():
    with pytest.raises(ValueError):
        synthesize({c: summary() for c in CONFIGS[:3]})


def test_partial_summary_is_refused():
    summaries = {c: summary() for c in CONFIGS}
    summaries["second_kitti"]["frames"] = 175
    with pytest.raises(ValueError):
        synthesize(summaries)
