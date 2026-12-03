"""A2 (STATUS 2026-12-03): layer shapes of every eligible backbone_2d chain (the Y1b chains), from the matched FP16
family. bmq:sparse-int8.  python experiments/phase_b/2026-12-03-iiswc/a2-cutlass/a2_shapes.py OUT.json"""
import importlib.util, json, sys
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import implicit_conv as ic

Y = Path("experiments/phase_b/2026-12-02-controlled")
s_ = importlib.util.spec_from_file_location("e2e", Y.parent / "2026-11-22-implicit-conv/e2e.py")
e2e = importlib.util.module_from_spec(s_); s_.loader.exec_module(e2e)
s_ = importlib.util.spec_from_file_location("y1", Y / "y1_bench.py")
y1 = importlib.util.module_from_spec(s_); s_.loader.exec_module(y1)

out = {}
with torch.inference_mode():
    for config in fe.CONFIGS:
        spec, entry, root, fp4, frames = fe.setup(config)
        best = e2e.best_harness(spec, entry, root); best._bmq_config = config
        e2e.bind_best(best, "fp16"); xs = y1.block_inputs(best, best.load_frame(frames[0]))
        chains = []
        for i, block in enumerate(best.model.backbone_2d.blocks):
            convs = ic.chain_spec(block, "fp16")
            if convs is None:
                continue
            n, c, h, w = xs[i].shape
            layers = []
            for conv, s, p in convs:
                layers.append({"c": conv.op.k // 9, "k": conv.op.n, "h": h, "w": w, "stride": s, "pad": p})
                h, w, c = (h + 2 * p - 3) // s + 1, (w + 2 * p - 3) // s + 1, conv.op.n
            chains.append({"block": i, "layers": layers})
        out[config] = chains
        print(config, [(ch["block"], len(ch["layers"])) for ch in chains], flush=True)
        del fp4, best; torch.cuda.empty_cache()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
