"""Probe (not a measurement): structure of the matched FP16 harness blocks; TRT 10 explicit INT8 Q/DQ conv build."""
import numpy as np, tensorrt as trt, torch
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline.active_dispatch import study_harness_from_spec
print("trt", trt.__version__)
L = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(L); net = b.create_network(0)
x = net.add_input("x", trt.float32, (1, 64, 32, 32))
s = net.add_constant(trt.Dims([]), trt.Weights(np.array(0.05, np.float32))).get_output(0)
q = net.add_quantize(x, s, trt.int8); dq = net.add_dequantize(q.get_output(0), s, trt.float32)
w = np.random.randn(64, 64, 3, 3).astype(np.float32)
wc = net.add_constant((64, 64, 3, 3), trt.Weights(w)).get_output(0)
ws = net.add_constant((64,), trt.Weights((np.abs(w).reshape(64, -1).max(1) / 127).astype(np.float32))).get_output(0)
wq = net.add_quantize(wc, ws, trt.int8); wq.axis = 0
wdq = net.add_dequantize(wq.get_output(0), ws, trt.float32); wdq.axis = 0
conv = net.add_convolution_nd(dq.get_output(0), 64, (3, 3), trt.Weights(), trt.Weights(np.zeros(64, np.float32)))
conv.set_input(1, wdq.get_output(0)); conv.padding_nd = (1, 1)
y = net.add_activation(conv.get_output(0), trt.ActivationType.RELU).get_output(0); y.name = "y"; net.mark_output(y)
c = b.create_builder_config(); c.set_flag(trt.BuilderFlag.INT8); c.set_flag(trt.BuilderFlag.FP16)
print("int8 build", b.build_serialized_network(net, c) is not None)
for config in fe.CONFIGS:
    spec, entry, root, fp4, _ = fe.setup(config)
    m = next(x for x in matched_baselines(entry) if "fp4" in x["for"])
    h = study_harness_from_spec(spec, "fp16", root, baseline_evidence(m))
    for i, blk in enumerate(h.model.backbone_2d.blocks):
        mods = list(blk)
        print(config, i, [type(z).__name__ for z in mods[:4]], getattr(getattr(mods[1], "op", None), "precision", None))
    h.remove_diagnostics(); fp4.remove_diagnostics(); del h, fp4; torch.cuda.empty_cache()
