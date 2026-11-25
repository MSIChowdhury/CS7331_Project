"""TensorRT engines for the dense 3x3 conv chains of backbone_2d (FP16, or INT8 with explicit Q/DQ).

E1 (STATUS 2026-11-24): FP16 chains inside the FP4 detector path. X1/X2 (STATUS 2026-11-25): FP16 or INT8 chains
inside the matched FP16 family under the fused FP16 glue ("best FP16", "best INT8").
Same blocks and boundary as implicit_conv (FP32 NCHW block input and output; deblocks, encoders and heads unchanged).
Each chain (Conv + folded BN + ReLU repeated) is one TensorRT 10 engine built from the folded FP32 weights, default
tactic search, built once per input shape and precision.
INT8: every conv input quantized per tensor (scale = calibrated amax / 127), weights per output channel (absmax / 127),
explicit Q/DQ so TensorRT runs INT8 convolutions with FP32 accumulation; FP16 allowed elsewhere in the engine.
install(model, precision, int8_scales) swaps the forward of every eligible block; implicit_conv.remove(model) undoes it.
"""
import types
import numpy as np
import tensorrt as trt
import torch
from src.pipeline import implicit_conv as ic

LOGGER = trt.Logger(trt.Logger.ERROR)


def _weights(op):
    w = op.weight[:op.n, :op.k].detach().float().reshape(op.n, op.k // 9, 3, 3).contiguous().cpu().numpy()
    b = op.bias.detach().float().cpu().numpy() if op.bias is not None else np.zeros(op.n, np.float32)
    return w, b


def _qdq(net, t, scale, axis=None):
    s = net.add_constant(trt.Dims([]) if np.ndim(scale) == 0 else (len(scale),),
                         trt.Weights(np.ascontiguousarray(scale, np.float32))).get_output(0)
    q = net.add_quantize(t, s, trt.int8)
    if axis is not None:
        q.axis = axis  # before the DQ layer is added: TensorRT validates the scale mode on add
    dq = net.add_dequantize(q.get_output(0), s, trt.float32)
    if axis is not None:
        dq.axis = axis
    return dq.get_output(0)


def build(spec, shape, int8=None, weights=None):
    """int8: None (FP16 engine) or one activation scale per conv (the conv's input amax / 127).
    weights: None (the folded weights) or [(w, b)] per conv from X2b fine-tuning."""
    builder = trt.Builder(LOGGER)
    net = builder.create_network(0)
    x = net.add_input("x", trt.float32, shape)
    y = x
    for i, (conv, s, p) in enumerate(spec):
        op = conv.op
        w, b = _weights(op) if weights is None else (weights[i][0].float().cpu().numpy(), weights[i][1].float().cpu().numpy())
        if int8 is None:
            layer = net.add_convolution_nd(y, op.n, (3, 3), trt.Weights(w), trt.Weights(b))
        else:
            ws = np.maximum(np.abs(w).reshape(op.n, -1).max(1), 1e-12) / 127
            wt = _qdq(net, net.add_constant(w.shape, trt.Weights(w)).get_output(0), ws, axis=0)
            layer = net.add_convolution_nd(_qdq(net, y, np.float32(int8[i])), op.n, (3, 3), trt.Weights(), trt.Weights(b))
            layer.set_input(1, wt)
        layer.stride_nd, layer.padding_nd = (s, s), (p, p)
        y = net.add_activation(layer.get_output(0), trt.ActivationType.RELU).get_output(0)
    y.name = "y"
    y.dtype = trt.float32
    net.mark_output(y)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if int8 is not None:
        config.set_flag(trt.BuilderFlag.INT8)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    blob = builder.build_serialized_network(net, config)
    if blob is None:
        raise RuntimeError("TensorRT chain build failed")
    engine = trt.Runtime(LOGGER).deserialize_cuda_engine(blob)
    return engine, engine.create_execution_context(), tuple(engine.get_tensor_shape("y"))


def chain_forward(self, x):
    x = x.float().contiguous()
    key = (tuple(x.shape), None if self._bmq_trt_int8 is None else tuple(self._bmq_trt_int8), id(self._bmq_trt_weights))
    if key not in self._bmq_trt:
        self._bmq_trt[key] = build(self._bmq_trt_spec, key[0], self._bmq_trt_int8, self._bmq_trt_weights)
    _, context, out_shape = self._bmq_trt[key]
    out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
    context.set_tensor_address("x", x.data_ptr()); context.set_tensor_address("y", out.data_ptr())
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("TensorRT chain execution failed")
    return out


def install(model, precision="fp4", int8_scales=None, int8_weights=None):
    """precision: the family's LoweredConv2d precision ("fp4" for E1, "fp16" for X1/X2).
    int8_scales: None for FP16 engines, else {block index: [activation scale per conv]}.
    int8_weights: None, else {block index: [(w, b) per conv]} (X2b fine-tuned INT8 weights)."""
    swapped = 0
    for i, block in enumerate(model.backbone_2d.blocks):
        spec = ic.chain_spec(block, precision)
        if spec is None:
            continue
        if not hasattr(block, "_bmq_trt"):
            block._bmq_trt, block._bmq_trt_spec = {}, spec
        block._bmq_trt_int8 = None if int8_scales is None else int8_scales[i]
        block._bmq_trt_weights = None if int8_weights is None else int8_weights[i]
        block.forward = types.MethodType(chain_forward, block)
        swapped += 1
    return swapped


def reference(block, x, layers=False):
    """FP32 F.conv2d chain from the same folded weights (check oracle); layers=True also returns each conv's input."""
    y, inputs = x.float(), []
    for conv, s, p in block._bmq_trt_spec:
        op = conv.op
        inputs.append(y)
        w = op.weight[:op.n, :op.k].float().reshape(op.n, op.k // 9, 3, 3)
        y = torch.relu(torch.nn.functional.conv2d(y, w, op.bias, stride=s, padding=p))
    return (y, inputs) if layers else y


def amax(t, rule):
    """Calibration statistic of one conv input: 'absmax' or 'pQ' (Q-th percentile of |x|, e.g. p99.99)."""
    a = t.abs().flatten()
    if rule == "absmax":
        return float(a.max())
    k = max(1, int(np.ceil((1 - float(rule[1:]) / 100) * a.numel())))
    return float(a.topk(k).values.min())


RULES = ("absmax", "p99.999", "p99.99", "p99.9", "p99")


def calibrate(h, model, ids, load, rules=RULES):
    """Per conv input of every chain, on the FP32 reference chain fed with the real block input.
    absmax: max over frames; percentiles: mean over frames. Returns {rule: {block: [scale per conv]}}."""
    stats, hooks = {}, []
    for i, block in enumerate(model.backbone_2d.blocks):
        if hasattr(block, "_bmq_trt_spec"):
            def hook(m, args, i=i):
                _, ins = reference(m, args[0], layers=True)
                stats.setdefault(i, []).append([[amax(t, r) for r in rules] for t in ins])
            hooks.append(block.register_forward_pre_hook(hook))
    for f in ids:
        h.run(load(f))
    torch.cuda.synchronize()
    for hk in hooks:
        hk.remove()
    out = {}
    for j, r in enumerate(rules):
        agg = max if r == "absmax" else (lambda xs: float(np.mean(xs)))
        out[r] = {i: [agg([fr[c][j] for fr in frames]) / 127 for c in range(len(frames[0]))] for i, frames in stats.items()}
    return out
