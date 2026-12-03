"""A2 (STATUS 2026-12-03, pre-registered): CUTLASS 4.9 CuTe DSL NVFP4 implicit-GEMM conv (upstream GeForce example) on
every layer of every eligible chain in shapes.json. Per unique layer: fastest accepted tile of TILES (upstream benchmark:
CUDA graphs, 10 warmups, 100 iterations, mean), one reference check at the chosen tile. Also the copy bandwidth for the
packing lower bound. bmq:cutlass49.  python a2_cutlass.py SHAPES.json OUT.json"""
import importlib.util, json, os, statistics, sys
from pathlib import Path
import torch
import cutlass

EX = Path(os.environ["CUTE_EXAMPLES"])
spec = importlib.util.spec_from_file_location("bsfprop", EX / "cute/blackwell_geforce/kernel/conv/dense_blockscaled_implicit_gemm_fprop.py")
up = importlib.util.module_from_spec(spec); spec.loader.exec_module(up)
TILES = [(128, 64, 128), (128, 128, 128), (128, 256, 128)]


def conv(l, tile, check):
    return up.run((1, l["c"], 1, l["h"], l["w"]), (l["k"], 1, 3, 3), (1, l["stride"], l["stride"]),
                  (0, l["pad"], l["pad"]), (0, l["pad"], l["pad"]), (1, 1, 1), tile_shape_mnk=tile,
                  warmup_iterations=10, iterations=100, skip_ref_check=not check, activation="relu",
                  use_bias=True, bias_dtype=cutlass.Float32)  # microseconds, mean


def copy_gbs():
    x = torch.empty(128 * 2 ** 20, dtype=torch.float16, device="cuda"); y = torch.empty_like(x)
    times = []
    for i in range(110):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); y.copy_(x); b.record(); b.synchronize()
        if i >= 10:
            times.append(a.elapsed_time(b))
    return 2 * x.numel() * 2 / (statistics.median(times) * 1e-3) / 1e9


def main():
    shapes, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    cache, out = {}, {"copy_gbs": copy_gbs(), "tiles": TILES, "configs": {}}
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
    print("copy GB/s", round(out["copy_gbs"], 1))


if __name__ == "__main__":
    main()
