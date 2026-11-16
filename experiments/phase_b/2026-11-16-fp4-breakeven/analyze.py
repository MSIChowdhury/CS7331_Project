"""Summarize sweep.json: per (N, K) speedup over the M grid, observed LiDAR shapes, and call-weighted per-config totals."""
import collections, json, sys
D = sys.argv[1]
sweep = json.load(open(f"{D}/sweep.json"))
rows = sweep["rows"]
t = lambda x, key: x[key]["cuda_median_ms"]
ideal = lambda x: t(x, "fp4_gemm") + x["pack_bandwidth_floor_ms"]  # standalone packer at the measured copy bandwidth
print(f"Measured copy bandwidth {sweep['copy_bandwidth_gbs']:.0f} GB/s; speedup = FP16* torch.mm / FP4 path (CUDA median)")
print("\n(1) Grid: FP4 pack+GEMM | ideal packer | GEMM only, at the largest M that fits, and the best over all M")
grid = collections.defaultdict(list)
for x in rows:
    if not x["observed"]:
        grid[(x["n"], x["k"])].append(x)
for (n, k), xs in sorted(grid.items()):
    xs.sort(key=lambda x: x["m"]); big = xs[-1]
    best = max(t(x, "fp16_mm") / t(x, "fp4_pack_gemm") for x in xs)
    print(f"  N={n:5d} K={k:5d}  M={big['m']:8d}: {t(big,'fp16_mm')/t(big,'fp4_pack_gemm'):.2f}x | "
          f"{t(big,'fp16_mm')/ideal(big):.2f}x | {t(big,'fp16_mm')/t(big,'fp4_gemm'):.2f}x   best p+g over M {best:.2f}x")
print("\n(2) Observed LiDAR shapes, call-weighted over the 5 recorded frames (per-call times summed)")
for config in ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"):
    calls = collections.Counter()
    for f in json.load(open(f"{D}/shapes-{config}.json"))["frames"]:
        calls.update(tuple(c) for c in f["calls"])
    by = {(x["m"], x["n"], x["k"]): x for x in rows if x["observed"]}
    tot = collections.Counter()
    for s, c in calls.items():
        x = by[s]
        for key in ("fp16_mm", "fp4_pack", "fp4_gemm", "fp4_pack_gemm"):
            tot[key] += c * t(x, key)
        tot["ideal"] += c * ideal(x); tot["floor"] += c * x["pack_bandwidth_floor_ms"]
    wins = sum(c for s, c in calls.items() if t(by[s], "fp16_mm") > t(by[s], "fp4_pack_gemm")) / sum(calls.values())
    print(f"  {config:22s} p+g {tot['fp16_mm']/tot['fp4_pack_gemm']:.2f}x | ideal packer {tot['fp16_mm']/tot['ideal']:.2f}x | "
          f"GEMM only {tot['fp16_mm']/tot['fp4_gemm']:.2f}x | pack {100*tot['fp4_pack']/tot['fp4_pack_gemm']:.0f}% of FP4 time, "
          f"{tot['fp4_pack']/tot['floor']:.2f}x its bandwidth floor | FP4 wins on {100*wins:.0f}% of calls")
