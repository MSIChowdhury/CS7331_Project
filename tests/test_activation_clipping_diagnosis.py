import pytest
import torch
from scripts.diagnose_pointpillars_block_quantization import qdq
from scripts.diagnose_pointpillars_activation_clipping import activation, probe


def test_signed_int8_endpoints_and_ties_are_correct():
    value=torch.tensor([-200.,-128.,-127.5,-0.5,0.5,126.5,127.5,200.])
    torch.testing.assert_close(qdq(value,1.),torch.tensor([-128.,-128.,-128.,0.,0.,126.,127.,127.]))


def test_clipping_and_rounding_controls_distinguish_tail_from_resolution():
    values=torch.tensor([-200.,0.25,128.,3.25])
    torch.testing.assert_close(activation(values,1.,"clipping"),torch.tensor([-128.,0.25,127.,3.25]))
    torch.testing.assert_close(activation(values,1.,"rounding"),torch.tensor([-200.,0.,128.,3.]))
    with pytest.raises(ValueError):
        activation(values,1.,"unknown")


def test_fixed_layer_tail_control_recovers_known_output_without_weight_changes():
    layer={"input_scale":1.,"weight":torch.tensor([[[[1.]]]]),
           "quantized_weight":torch.tensor([[[[1.]]]]),"bias":torch.tensor([0.]),
           "stride":(1,1),"padding":(0,0),"dilation":(1,1),"groups":1}
    value=torch.tensor([[[[200.25,1.25]]]])
    native=probe(value,[layer],"full",True)[0]
    unbounded=probe(value,[layer],"full",True,restore_clipping=0)[0]
    torch.testing.assert_close(native,torch.tensor([[[[127.,1.]]]]))
    torch.testing.assert_close(unbounded,torch.tensor([[[[200.,1.]]]]))
    assert layer["weight"].item()==1.
