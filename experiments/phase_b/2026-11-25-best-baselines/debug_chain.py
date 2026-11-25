"""Debug (not a measurement): per-block error of TRT FP16/INT8 chains vs the FP32 reference and a torch fake-quant
INT8 emulation; and the glue's own contribution. pointpillars_kitti, 3 selection frames."""
import importlib.util, json
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu, implicit_conv as ic, trt_chain
I = Path("experiments/phase_b/2026-11-22-implicit-conv")
def mod(n):
    s = importlib.util.spec_from_file_location(n, I / f"{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
e2e, qat = mod("e2e"), mod("qat")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
rel = lambda a, b: float(((a - b) ** 2).mean() / (b ** 2).mean())
def fq(t, s): return (t / s).round().clamp(-127, 127) * s
def emul(block, x, sc):
    y = x.float()
    for (conv, s, p), a in zip(block._bmq_trt_spec, sc):
        op = conv.op; w = op.weight[:op.n, :op.k].float().reshape(op.n, op.k // 9, 3, 3)
        ws = w.abs().reshape(op.n, -1).amax(1).clamp_min(1e-12)[:, None, None, None] / 127
        y = torch.relu(torch.nn.functional.conv2d(fq(y, a), fq(w, ws), op.bias, stride=s, padding=p))
    return y
with torch.inference_mode():
    c = "pointpillars_kitti"
    spec, entry, root, fp4, _ = fe.setup(c); fp4.remove_diagnostics(); del fp4
    h = e2e.best_harness(spec, entry, root)
    _, _, sel, load = qat.frames_for(c, h, spec, entry)
    rec = json.loads(Path("experiments/phase_b/2026-11-25-best-baselines/int8").joinpath(f"{c}.json").read_text()) if False else None
    fu.configure(None); ic.remove(h.model)
    ref = [e2e.backbone_output(h, load(f))[0] for f in sel[:3]]
    fu.configure(None, True, True)
    print("fused glue, no chains vs unfused", [rel(e2e.backbone_output(h, load(f))[0], r) for f, r in zip(sel[:3], ref)])
    trt_chain.install(h.model, "fp16")
    print("fp16 chains vs unfused", [rel(e2e.backbone_output(h, load(f))[0], r) for f, r in zip(sel[:3], ref)])
    cal = trt_chain.calibrate(h, h.model, sel[:3], load)
    print("scales", {r: {k: [round(x, 4) for x in v] for k, v in d.items()} for r, d in cal.items()})
    ins = {}
    hooks = [b.register_forward_pre_hook(lambda m, a, i=i: ins.__setitem__(i, a[0].clone())) for i, b in enumerate(h.model.backbone_2d.blocks)]
    h.run(load(sel[0])); [k.remove() for k in hooks]
    for i, b in enumerate(h.model.backbone_2d.blocks):
        x = ins[i]; r = trt_chain.reference(b, x)
        print("block", i, "fp16 trt vs fp32", rel(trt_chain.chain_forward(b, x), r))
        b._bmq_trt_int8 = cal["absmax"][i]; b._bmq_trt.pop((tuple(x.shape), True), None)
        print("   int8 trt vs fp32", rel(trt_chain.chain_forward(b, x), r), " torch int8 emul vs fp32", rel(emul(b, x, cal["absmax"][i]), r))
        b._bmq_trt_int8 = None
