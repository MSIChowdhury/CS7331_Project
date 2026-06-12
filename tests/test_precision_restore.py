import pytest

torch = pytest.importorskip("torch")

from src.precision.apply import precision_context


def test_precision_context_restores_layer_state_and_marker():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    before = {key: value.detach().clone() for key, value in model[0].state_dict().items()}

    with precision_context(model, "0", "fp8", simulate=True):
        assert model[0]._apollo_precision == "fp8"
        with torch.no_grad():
            model[0].weight.add_(1.0)

    assert not hasattr(model[0], "_apollo_precision")
    after = model[0].state_dict()
    for key, value in before.items():
        assert torch.equal(value, after[key])
