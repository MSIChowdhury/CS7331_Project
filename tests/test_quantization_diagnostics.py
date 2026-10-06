import pytest
import torch
from src.pipeline.quantization_diagnostics import (
    CONTROLS, candidate_trace, feature_metrics, quantization_metrics, reference_trace)


def test_feature_metrics_known_perturbation_and_zero_reference():
    ref = torch.tensor([3., 4.])
    metrics = feature_metrics(2 * ref, ref)
    assert metrics["relative_l2"] == pytest.approx(1.)
    assert metrics["cosine"] == pytest.approx(1.)
    assert metrics["norm_ratio"] == pytest.approx(2.)
    assert feature_metrics(torch.ones(2), torch.zeros(2))["relative_l2"] is None
    assert feature_metrics(torch.zeros(2), torch.zeros(2))["relative_l2"] == 0.


@pytest.mark.parametrize("bad", [torch.ones(3), torch.tensor([float("nan"), 0.])])
def test_feature_metrics_reject_incompatible_or_nonfinite(bad):
    with pytest.raises(ValueError):
        feature_metrics(bad, torch.ones(2))


def test_quantization_accounting_preserves_existing_zeros():
    values = torch.tensor([0., 0.2, -0.4, 1., 128., -129.])
    metrics = quantization_metrics(values, 1.)
    assert metrics["clipped_fraction"] == pytest.approx(2/6)
    assert metrics["rounded_to_zero_fraction"] == pytest.approx(3/6)
    assert metrics["nonzero_rounded_to_zero_fraction"] == pytest.approx(2/5)
    assert metrics["original_zero_fraction"] == pytest.approx(1/6)
    assert quantization_metrics(torch.zeros(2), 1.)["nonzero_rounded_to_zero_fraction"] is None


@pytest.mark.parametrize("scale", [0., -1., float("nan"), float("inf")])
def test_quantization_reject_bad_scale(scale):
    with pytest.raises(ValueError):
        quantization_metrics(torch.ones(2), scale)


class Scale(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, value):
        return value * self.scale


def topology():
    reference = torch.nn.Module()
    reference.blocks = torch.nn.ModuleList([Scale(1.), Scale(2.), Scale(3.)])
    reference.deblocks = torch.nn.ModuleList([
        torch.nn.Sequential(Scale(2.), Scale(1.), torch.nn.ReLU(inplace=True)) for _ in range(3)])
    candidate = torch.nn.Module()
    candidate.engines = [Scale(0.5), Scale(2.), Scale(3.)]
    candidate.downsample = None
    candidate.deblocks = torch.nn.ModuleDict({str(i): reference.deblocks[i] for i in range(3)})
    return reference, candidate


def test_substitutions_localize_early_drift_without_changing_backend():
    ref, candidate = topology()
    value = torch.tensor([[[[-1., 2.]]]])
    expected = reference_trace(ref, value)
    native = candidate_trace(candidate, value)
    assert feature_metrics(native["output"], expected["output"])["relative_l2"] == pytest.approx(0.5)
    repaired = candidate_trace(candidate, value, ref, *CONTROLS["fp32_block_0"])
    torch.testing.assert_close(repaired["output"], expected["output"], rtol=0, atol=0)
    late = candidate_trace(candidate, value, ref, *CONTROLS["fp32_block_2"])
    torch.testing.assert_close(late["output"], native["output"], rtol=0, atol=0)
    assert candidate.engines[0].scale == 0.5
    assert (expected["bn"][0] < 0).any()  # preserved before the in-place ReLU
    with pytest.raises(ValueError):
        candidate_trace(candidate, value, replace_blocks=(0,))
    with pytest.raises(ValueError):
        candidate_trace(candidate, value, ref, replace_blocks=(3,))
