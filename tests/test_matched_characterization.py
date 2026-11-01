"""Matched-FP16 Phase B summaries use each tier's own family reference and keep the production view."""
import pytest
from scripts.matched_characterization import summarize
from src.pipeline.active_scope import ACTIVE_PRECISIONS
from src.pipeline.stage_harness import CONDITIONS

FRAMES = ["{:06d}".format(i) for i in range(200)]


def rows(tier, full, backbone, nms=1.0, other=1.0):
    """Synthetic rows: ablating a stage removes its cost; preprocess/encode/head_nms cost `other` each."""
    cost = {"preprocess": other, "encode": other, "backbone": backbone, "head_nms": other}
    out = []
    for frame in FRAMES:
        for kind, stage in CONDITIONS:
            value = full if kind == "full" else (nms if kind == "isolated" else full - cost[stage])
            out.append({"frame_id": frame, "backbone_precision": tier, "measurement": kind, "stage": stage,
                        "latency_median_ms": str(value), "experiment": "phase_b_characterization",
                        "warmup": "10", "repeats": "100", "pipeline": "pointpillars", "dataset": "kitti"})
    return out


def grid():
    cells = {"fp16": rows("fp16", 10, 4), "bf16": rows("bf16", 9, 3), "fp8": rows("fp8", 8.5, 2.5),
             "int8": rows("int8", 8, 2), "fp4": rows("fp4", 14, 5, other=3)}
    baselines = {"fp4": rows("fp16", 12, 6, other=2)}
    return cells, baselines


def test_fp4_is_compared_with_its_matched_fp16():
    result = summarize(*grid(), FRAMES)
    fp4 = result["tiers"]["fp4"]
    assert fp4["matched_fp16"] == "separate family baseline"
    assert fp4["versus_matched_fp16"]["measured_speedup"] == pytest.approx(12 / 14)
    assert fp4["versus_production_fp16"]["measured_speedup"] == pytest.approx(10 / 14)
    assert fp4["matched_over_production_fp16"] == pytest.approx(1.2)
    f = 6 / 12
    predicted = 1 / (1 - f + 5 / 12)
    assert result["observations"]["E1"]["gap_at_fp4_pct"] == pytest.approx(100 * (predicted - 12 / 14) / predicted)


def test_tiers_without_a_separate_baseline_use_the_own_fp16_cell():
    result = summarize(*grid(), FRAMES)
    int8 = result["tiers"]["int8"]
    assert int8["matched_fp16"] == "own FP16 cell"
    assert int8["versus_matched_fp16"] == int8["versus_production_fp16"]


def test_e2_uses_the_matched_reference_and_reports_production():
    cells, baselines = grid()
    result = summarize(cells, baselines, FRAMES)
    assert result["observations"]["E2"]["fp16"] == "backbone" and result["observations"]["E2"]["fp4"] == "backbone"
    assert result["observations"]["E2"]["production_fp16"] == "backbone"


@pytest.mark.parametrize("change", ["missing_tier", "partial", "fp16_baseline", "wrong_precision"])
def test_incomplete_or_mislabelled_input_is_refused(change):
    cells, baselines = grid()
    if change == "missing_tier":
        cells.pop("bf16")
    elif change == "partial":
        cells["fp8"] = cells["fp8"][:-1]
    elif change == "fp16_baseline":
        baselines["fp16"] = rows("fp16", 10, 4)
    else:
        baselines["fp4"] = rows("fp4", 12, 6)
    with pytest.raises(ValueError):
        summarize(cells, baselines, FRAMES)


def test_all_five_cells_are_required():
    assert set(grid()[0]) == set(ACTIVE_PRECISIONS)
