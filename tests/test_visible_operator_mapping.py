"""The evidence reader must reject opaque or ambiguous fused identities."""
import pytest
from scripts.summarize_visible_pointpillars import resolve_trt_identity

def test_myelin_exact_operator_identity():
    expected={"conv1","conv2"}
    layer,basis=resolve_trt_identity(["ExecutionContext::enqueue","{ForeignNode[group]}"],
        [[],["conv2"],[]],expected)
    assert layer=="conv2"
    assert "Myelin" in basis

@pytest.mark.parametrize("stacks", [[],[[]],[["unknown"]],[["conv1"],["conv2"]],
    [["conv1","conv2"]],[["conv1"],["conv1"]]])
def test_opaque_or_ambiguous_group_rejected(stacks):
    with pytest.raises(ValueError):
        resolve_trt_identity(["ExecutionContext::enqueue","{ForeignNode[group]}"],
            stacks,{"conv1","conv2"})

@pytest.mark.parametrize("stack",[[],["conv1"],["wrong","conv1"],
    ["ExecutionContext::enqueue","unknown"]])
def test_bad_runtime_identity_rejected(stack):
    with pytest.raises(ValueError):
        resolve_trt_identity(stack,[],{"conv1"})

def test_individual_layer_identity():
    assert resolve_trt_identity(["ExecutionContext::enqueue","conv1"],[],{"conv1"})[0]=="conv1"
