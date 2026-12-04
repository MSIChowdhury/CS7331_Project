"""A6 (STATUS 2026-12-04, pre-registered): the second 8-bit reference. CUTLASS 4.9's sm_120 dense implicit-GEMM conv
(CuTe DSL example) accepts no INT8, so we time its FP8 path: E4M3 inputs and E4M3 output, FP32 accumulate, fused bias
and ReLU, so it chains without a packing pass like the INT8 twin. Same layers, tiles tried and timing as a2_cutlass.py
(upstream benchmark: CUDA graphs, 10 warmups, 100 iterations, mean), one reference check at the chosen tile.
bmq:cutlass49.  python a6_cutlass_fp8.py SHAPES.json OUT.json"""
import importlib.util, json, os, sys
from pathlib import Path
import cutlass

EX = Path(os.environ["CUTE_EXAMPLES"])
spec = importlib.util.spec_from_file_location("dfprop", EX / "cute/blackwell_geforce/kernel/conv/dense_implicit_gemm_fprop.py")
up = importlib.util.module_from_spec(spec); spec.loader.exec_module(up)
TILES = [(128, 64, 128), (128, 128, 128), (128, 256, 128), (128, 64, 64), (128, 128, 64)]


def conv(l, tile, check):
    return up.run((1, l["c"], 1, l["h"], l["w"]), (l["k"], 1, 3, 3), (1, l["stride"], l["stride"]),
                  (0, l["pad"], l["pad"]), (0, l["pad"], l["pad"]), (1, 1, 1), ab_dtype=cutlass.Float8E4M3FN,
                  d_dtype=cutlass.Float8E4M3FN, acc_dtype=cutlass.Float32, tile_shape_mnk=tile, warmup_iterations=10,
                  iterations=100, skip_ref_check=not check, activation="relu", use_bias=True,
                  bias_dtype=cutlass.Float32)  # microseconds, mean


def main():
    shapes, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    cache, out = {}, {"tiles": TILES, "configs": {}}
    for config, chains in shapes.items():
        rows = []
        for ch in chains:
            for j, l in enumerate(ch["layers"]):
                key = json.dumps(l, sort_keys=True)
                if key not in cache:
                    tried = {}
                    for tile in TILES:
                        try:
                            tried[str(tile)] = conv(l, tile, False)
                        except Exception as e:  # can_implement rejects, or compile fails
                            tried[str(tile)] = f"{type(e).__name__}: {str(e)[:120]}"
                    ok = {t: v for t, v in tried.items() if isinstance(v, float)}
                    best = min(ok, key=ok.get)
                    conv(l, eval(best), True)  # raises if the reference check fails
                    cache[key] = {"us": ok[best], "tile": best, "tried": tried}
                    print(config, ch["block"], j, l, cache[key]["tile"], round(cache[key]["us"], 2), flush=True)
                rows.append({"block": ch["block"], "layer": j, **l, **cache[key]})
        out["configs"][config] = rows
        out_path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
