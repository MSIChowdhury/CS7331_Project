"""E1 (STATUS 2026-11-24): TensorRT FP16 engines for the dense 3x3 conv chains, inside the FP4 detector path.

Same blocks and same boundary as implicit_conv (FP32 NCHW block input, FP32 NCHW block output; deblocks, encoders and
heads unchanged), but each chain (Conv + folded BN + ReLU repeated) is one TensorRT 10 engine built in FP16 from the
folded FP32 weights, default tactic search. Engines are built once per input shape. install(model) swaps the forward
of every block implicit_conv would swap; implicit_conv.remove(model) undoes it.
"""
import types
import tensorrt as trt
import torch
from src.pipeline import implicit_conv as ic

LOGGER = trt.Logger(trt.Logger.ERROR)


def build(spec, shape):
    builder = trt.Builder(LOGGER)
    net = builder.create_network(0)
    x = net.add_input("x", trt.float32, shape)
    y = x
    for conv, s, p in spec:
        op = conv.op
        w = op.weight[:op.n, :op.k].detach().float().reshape(op.n, op.k // 9, 3, 3).contiguous().cpu().numpy()
        b = (op.bias.detach().float().cpu().numpy() if op.bias is not None else
             torch.zeros(op.n).numpy())
        layer = net.add_convolution_nd(y, op.n, (3, 3), trt.Weights(w), trt.Weights(b))
        layer.stride_nd, layer.padding_nd = (s, s), (p, p)
        y = net.add_activation(layer.get_output(0), trt.ActivationType.RELU).get_output(0)
    y.name = "y"
    y.dtype = trt.float32
    net.mark_output(y)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    blob = builder.build_serialized_network(net, config)
    if blob is None:
        raise RuntimeError("TensorRT chain build failed")
    engine = trt.Runtime(LOGGER).deserialize_cuda_engine(blob)
    return engine, engine.create_execution_context(), tuple(engine.get_tensor_shape("y"))


def chain_forward(self, x):
    x = x.float().contiguous()
    key = tuple(x.shape)
    if key not in self._bmq_trt:
        self._bmq_trt[key] = build(self._bmq_trt_spec, key)
    _, context, out_shape = self._bmq_trt[key]
    out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
    context.set_tensor_address("x", x.data_ptr()); context.set_tensor_address("y", out.data_ptr())
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("TensorRT chain execution failed")
    return out


def install(model):
    swapped = 0
    for block in model.backbone_2d.blocks:
        spec = ic.chain_spec(block)
        if spec is None:
            continue
        if not hasattr(block, "_bmq_trt"):
            block._bmq_trt, block._bmq_trt_spec = {}, spec
        block.forward = types.MethodType(chain_forward, block)
        swapped += 1
    return swapped


def reference(block, x):
    """FP32 F.conv2d chain from the same folded weights (check oracle)."""
    y = x.float()
    for conv, s, p in block._bmq_trt_spec:
        op = conv.op
        w = op.weight[:op.n, :op.k].float().reshape(op.n, op.k // 9, 3, 3)
        y = torch.relu(torch.nn.functional.conv2d(y, w, op.bias, stride=s, padding=p))
    return y
