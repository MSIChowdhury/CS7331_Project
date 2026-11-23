"""A1 input: every dense LoweredConv2d call (geometry, activation scale, the module that follows) on 1 sweep frame
per configuration, FP4 family under the F3 glue. -> shapes.json"""
import json
from pathlib import Path
import torch
from scripts.fused_e2e import CONFIGS, setup
from src.pipeline import fused_lowering
from src.pipeline.matrix_lowering import LoweredConv2d

out, current = {}, []
original = None


def hooked(self, x):
    y = original(self, x)
    current.append({"name": self.op.name, "input": list(x.shape), "output": list(y.shape), "cout": self.out_channels,
                    "kernel": list(self.kernel_size), "stride": list(self.stride), "padding": list(self.padding),
                    "dilation": list(self.dilation), "bias": self.op.bias is not None,
                    "activation_global": float(self.op.activation_global), "weight_global": float(self.op.weight_global)})
    return y


with torch.inference_mode():
    for config in CONFIGS:
        spec, entry, root, harness, frames = setup(config)
        fused_lowering.configure_f3("fp4")
        if LoweredConv2d.forward is not hooked:
            original = LoweredConv2d.forward
            LoweredConv2d.forward = hooked
        raw = harness.load_frame(frames[0])
        current.clear(); harness.run(raw); torch.cuda.synchronize()
        seq = [n for n, _ in harness.deployed.model.named_modules()] if hasattr(harness, "deployed") else []
        out[config] = list(current)
        print(config, len(current), "conv calls", flush=True)
        for c in current:
            print("  ", c["name"], c["input"], "->", c["output"], "k", c["kernel"], "s", c["stride"], flush=True)
        LoweredConv2d.forward = original
        fused_lowering.configure(None)
        del harness; torch.cuda.empty_cache()
Path(__file__).with_name("shapes.json").write_text(json.dumps(out, indent=2, default=int) + "\n")
