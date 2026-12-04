"""A6 (STATUS 2026-12-04, pre-registered): tile and pipeline-depth sweep of the packed INT8 twin, in Y1b's setting.
bmq:sparse-int8, GPU alone, clock locked by the runner. Per config, the real block inputs of the first sweep frame on
the matched FP16 family with the X2b weights and scales (as y1_bench.py packed_int8).
  1. Gate: every tile's chain output equals the original kernel's (src/pipeline/native/int8_implicit.cu) bit for bit.
  2. Per chain: the original kernel, TensorRT INT8, and the chain at each tile (all layers one tile); 10 warmups +
     100 CUDA-event-timed calls, median, order shuffled per chain (--seed).
  3. Per layer: each layer alone at each tile (same timing), the fastest tile per layer, then the chain at those picks.
  python experiments/phase_b/2026-12-03-iiswc/a6-int8/a6_bench.py --seed S --output DIR"""
import argparse
import importlib.util
import json
import os
import random
from pathlib import Path
import torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline import int8_implicit as i8

HERE = Path(__file__).parent
CTRL = HERE.parent.parent / "2026-12-02-controlled"
s_ = importlib.util.spec_from_file_location("y1_bench", CTRL / "y1_bench.py")
y1 = importlib.util.module_from_spec(s_); s_.loader.exec_module(y1)
e2e = y1.e2e


def load_ext():
    from torch.utils.cpp_extension import load as build
    cache = HERE / "cache"; cache.mkdir(exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    return build(name="bmq_a6_int8_tiles", sources=[str(HERE / "int8_tiles.cpp"), str(HERE / "int8_tiles.cu")],
                 build_directory=str(cache), extra_cflags=["-O2"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"], verbose=False)


def layer_inputs(block, x):
    """[(packed INT8 input, geometry, layer)] per conv of the chain, from the original kernel."""
    ext, layers = i8.load(), block._bmq_i8
    n, c, h, w = x.shape
    act, out = ext.quantize_nchw(x.float().contiguous(), layers[0]["a"]), []
    for i, L in enumerate(layers):
        last = i == len(layers) - 1
        s, p, cout = L["stride"], L["pad"], L["cout"]
        geo = ic.geometry(n, h, w, c, cout, 3, 3, s, s, p, p)
        out.append((act, geo, L, 0.0 if last else layers[i + 1]["a"], last))
        _, act = ext.conv(act, L["wq"], L["ws"], L["b"], geo, L["a"], True, 0.0 if last else layers[i + 1]["a"], last)
        h, w, c = (h + 2 * p - 3) // s + 1, (w + 2 * p - 3) // s + 1, cout
    return out


def chain(ext6, block, x, tiles):
    """The block's FP32 output with layer i at tile index tiles[i] (int8_implicit.chain_forward otherwise)."""
    layers = block._bmq_i8
    n, c, h, w = x.shape
    act, out = i8.load().quantize_nchw(x.float().contiguous(), layers[0]["a"]), None
    for i, L in enumerate(layers):
        last = i == len(layers) - 1
        s, p, cout = L["stride"], L["pad"], L["cout"]
        out, act = ext6.conv(tiles[i], act, L["wq"], L["ws"], L["b"], ic.geometry(n, h, w, c, cout, 3, 3, s, s, p, p),
                             L["a"], True, 0.0 if last else layers[i + 1]["a"], last)
        h, w, c = (h + 2 * p - 3) // s + 1, (w + 2 * p - 3) // s + 1, cout
    return out


def valid(ext6, t, block):
    bn = ext6.tile(t)[1]
    return all(L["cout"] % bn == 0 for L in block._bmq_i8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--seed", type=int, default=7331)
    p.add_argument("--configs", nargs="+", default=list(fe.CONFIGS))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    ext6 = load_ext()
    tiles = list(range(ext6.count()))
    rng, out = random.Random(args.seed), {"tiles": {t: ext6.tile(t) for t in tiles}}
    with torch.inference_mode():
        for config in args.configs:
            spec, entry, root, _, frames = fe.setup(config)
            best = e2e.best_harness(spec, entry, root); best._bmq_config = config
            e2e.bind_best(best, "fp16"); xs = y1.block_inputs(best, best.load_frame(frames[0]))
            rows = []
            for b, block in enumerate(best.model.backbone_2d.blocks):
                if ic.chain_spec(block, "fp16") is None:
                    continue
                e2e.bind_best(best, "int8", packed=True)
                block = best.model.backbone_2d.blocks[b]; x = xs[b]
                ref = i8.chain_forward(block, x)
                n_layers = len(block._bmq_i8)
                ok = {t: bool(torch.equal(chain(ext6, block, x, [t] * n_layers), ref)) for t in tiles if valid(ext6, t, block)}
                if not all(ok.values()):
                    raise SystemExit(f"bit-exact gate failed: {config} block {b}: {ok}")
                runs = {"packed_int8": lambda: i8.chain_forward(block, x)}  # direct call, like the tiles (no module hooks)
                for t in ok:
                    runs[f"tile{t}"] = lambda t=t: chain(ext6, block, x, [t] * n_layers)
                order = list(runs); rng.shuffle(order)
                chain_ms = {k: y1.timed(runs[k]) for k in order}
                inputs, per_layer = layer_inputs(block, x), []
                for act, geo, L, nxt, last in inputs:
                    lt = {}
                    for t in rng.sample(list(ok), len(ok)):
                        if L["cout"] % ext6.tile(t)[1] == 0:
                            lt[t] = y1.timed(lambda: ext6.conv(t, act, L["wq"], L["ws"], L["b"], geo, L["a"], True, nxt, last))
                    per_layer.append({"geometry": geo, "ms": lt, "best": min(lt, key=lt.get)})
                picks = [pl["best"] for pl in per_layer]
                if not torch.equal(chain(ext6, block, x, picks), ref):
                    raise SystemExit(f"bit-exact gate failed for per-layer picks: {config} block {b}")
                chain_ms["per_layer_best"] = y1.timed(lambda: chain(ext6, block, x, picks))
                e2e.bind_best(best, "int8")  # TensorRT INT8, same session
                blk = best.model.backbone_2d.blocks[b]
                chain_ms["trt_int8"] = y1.timed(lambda: blk.forward(x))
                xq = x.float().contiguous()  # the first-layer quantize pass, which a CUTLASS 8-bit chain also needs
                quant_ms = y1.timed(lambda: i8.load().quantize_nchw(xq, block._bmq_i8[0]["a"]))
                rows.append({"block": b, "shape": list(x.shape), "bit_exact": ok, "chain_ms": chain_ms, "quantize_first_ms": quant_ms,
                             "per_layer": per_layer, "per_layer_picks": picks})
                print(config, b, {k: round(v, 4) for k, v in chain_ms.items()}, flush=True)
            out[config] = rows
            fu.configure(None); ic.remove(best.model); best.remove_diagnostics()
            del best; torch.cuda.empty_cache()
            (args.output / "a6.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
