"""FP4 break-even model helpers."""
import math
from scripts.fp4_breakeven_model import breakeven_n, model


def test_breakeven_interpolates_in_log_n_and_none_without_crossing():
    assert math.isclose(breakeven_n([(256, 0.5), (1024, 1.5)]), 512.0)
    assert math.isclose(breakeven_n([(1024, 1.5), (256, 0.5)]), 512.0)  # order-independent
    assert breakeven_n([(256, 0.5), (1024, 0.9)]) is None


def test_model_is_overhead_plus_roofline_max():
    params = [math.log(0.01), math.log(1e9), math.log(1e12)]  # c ms, bytes/ms, flops/ms
    m, n, k = 1024, 1024, 1024
    memory = (2 * m * k + 2 * n * k + 2 * m * n) / 1e9
    compute = 2 * m * n * k / 1e12
    assert math.isclose(model(params, "fp16_mm", m, n, k), 0.01 + max(memory, compute))
    assert math.isclose(model(params, "fp4_pack", m, n, k), 0.01 + 4.5625 * m * k / 1e9)
