"""W4b-0: the F4 packer (quantize once, gather packed blocks) must give byte-identical FP4 operands (values and E4M3
scales) to F3 on every gathered layer. Runs 5 sweep frames per config with the F3 glue and, at every FP4 operand
build, also builds the operand with F4 and compares bytes. Prints per config: layers checked, sparse layers, mismatches."""
import collections
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu

counts = collections.Counter()
original = fu.raw_fp4


def checked(op, x, table, shape, rows):
    m = max(32, fu.ceil_to(rows, 32))
    g = fu.STATE["gather"]
    a = g.gather_pack(x, table, shape, m, op.padded_n, op.padded_k, op.activation_global, 2)
    b = g.gather_pack(x, table, shape, m, op.padded_n, op.padded_k, op.activation_global, 3)
    counts["layers"] += 1
    counts["sparse"] += int(shape[0] == 3)
    counts["mismatch"] += int(not (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])))
    return original(op, x, table, shape, rows)


fu.raw_fp4 = checked
with torch.inference_mode():
    for config in fe.CONFIGS:
        counts.clear()
        spec, entry, root, fp4, frames = fe.setup(config)
        fu.configure_f3("fp4")
        for frame in frames[:5]:
            fp4.run(fp4.load_frame(frame))
        torch.cuda.synchronize()
        print(config, dict(counts), flush=True)
        fu.configure(None); fp4.remove_diagnostics(); del fp4; torch.cuda.empty_cache()
