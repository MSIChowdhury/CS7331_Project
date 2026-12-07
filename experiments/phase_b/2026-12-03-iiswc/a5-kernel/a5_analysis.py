"""Score A5 (STATUS 2026-12-03). Per chain and kernel family: kernel time, DRAM bytes, duration-weighted tensor-pipe and
DRAM % of peak, achieved occupancy, registers, shared memory, waves, top stall reasons; analytic FLOPs from
a2-cutlass/shapes.json give TFLOP/s and FLOP/byte. P1: our packed FP4 conv kernels below 25% tensor and 50% DRAM on every
chain. Writes a5_results.json."""
import csv, json, sys
from pathlib import Path

K = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent  # headless/ rerun (2026-12-07)
SHAPES = json.loads((Path(__file__).parent.parent / "a2-cutlass/shapes.json").read_text())
CONFIGS = ["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"]
KERNELS = ["packed_fp4", "packed_int8", "trt_int8", "trt_fp16"]
TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
STALL = "smsp__average_warps_issue_stalled_"


def load(path):
    rows = list(csv.reader([l for l in path.open() if l.startswith('"')]))
    h = rows[0]
    return [dict(zip(h, r)) for r in rows[2:]]


def f(r, k):
    try:
        return float(r[k].replace(",", ""))
    except (KeyError, ValueError):
        return 0.0


def is_conv(name):
    return any(s in name for s in ("implicit_conv", "fprop", "Fprop", "conv")) and "convert_kernel" not in name


def summarize(kernels, flops):
    conv = [r for r in kernels if is_conv(r["Kernel Name"])]
    t = sum(f(r, "gpu__time_duration.sum") for r in conv)
    w = lambda k: sum(f(r, k) * f(r, "gpu__time_duration.sum") for r in conv) / t
    stalls = {k[len(STALL):].replace("_per_issue_active.ratio", ""): w(k) for k in conv[0] if k.startswith(STALL)}
    dram = sum(f(r, "dram__bytes_read.sum") + f(r, "dram__bytes_write.sum") for r in conv)
    return {"all_ns": sum(f(r, "gpu__time_duration.sum") for r in kernels), "conv_ns": t, "conv_kernels": len(conv),
            "other_kernels": sorted({r["Kernel Name"][:60] for r in kernels if not is_conv(r["Kernel Name"])}),
            "tensor_pct": w(TENSOR), "dram_pct": w("dram__bytes_read.sum.pct_of_peak_sustained_elapsed") +
            w("dram__bytes_write.sum.pct_of_peak_sustained_elapsed"), "sm_pct": w("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
            "achieved_occupancy_pct": w("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "theoretical_occupancy_pct": w("sm__maximum_warps_per_active_cycle_pct"),
            "registers": max(f(r, "launch__registers_per_thread") for r in conv),
            "smem_per_block": max(f(r, "launch__shared_mem_per_block") for r in conv),
            "waves_per_sm": w("launch__waves_per_multiprocessor"), "dram_bytes": dram,
            "tflops": flops / t / 1e3, "flop_per_byte": flops / dram if dram else None,
            "top_stalls": sorted(stalls.items(), key=lambda kv: -kv[1])[:3]}


def chain_flops(config, idx):
    return sum(2 * ((l["h"] + 2 * l["pad"] - 3) // l["stride"] + 1) * ((l["w"] + 2 * l["pad"] - 3) // l["stride"] + 1)
               * l["k"] * 9 * l["c"] for l in SHAPES[config][idx]["layers"])


out, p1 = {}, True
for c in CONFIGS:
    for k in KERNELS:
        groups, cur = [], None
        for r in load(K / f"{c}-{k}.csv"):
            if "spin_kernel" in r["Kernel Name"]:
                cur = []; groups.append(cur)
            else:
                cur.append(r)
        assert len(groups) == len(SHAPES[c]), (c, k, len(groups))
        for i, g in enumerate(groups):
            s = summarize(g, chain_flops(c, i))
            out.setdefault(f"{c}/{SHAPES[c][i]['block']}", {})[k] = s
            if k == "packed_fp4":
                p1 &= s["tensor_pct"] < 25 and s["dram_pct"] < 50
# CUTLASS: one marker per unique layer; the conv kernel runs twice (compile check, timed iteration); keep the last
layers = json.loads((K / "cutlass_layers.json").read_text())
groups, cur = [], None
for r in load(K / "cutlass.csv"):
    if "spin_kernel" in r["Kernel Name"]:
        cur = []; groups.append(cur)
    elif "FpropKernel" in r["Kernel Name"]:
        cur.append(r)
assert len(groups) == len(layers)
cut = {json.dumps(l, sort_keys=True): g[-1] for l, g in zip(layers, groups)}
for c in CONFIGS:
    for i, ch in enumerate(SHAPES[c]):
        rows = [cut[json.dumps(l, sort_keys=True)] for l in ch["layers"]]
        out[f"{c}/{ch['block']}"]["cutlass_conv"] = summarize(rows, chain_flops(c, i))
(K / "a5_results.json").write_text(json.dumps({"P1_holds": p1, "chains": out}, indent=1) + "\n")
print("P1", p1)
for ch, d in out.items():
    print(ch)
    for k, s in d.items():
        print(f"  {k:13s} conv {s['conv_ns']/1e3:7.1f}us all {s['all_ns']/1e3:7.1f}us  tensor {s['tensor_pct']:5.1f}% "
              f"dram {s['dram_pct']:5.1f}% occ {s['achieved_occupancy_pct']:5.1f}/{s['theoretical_occupancy_pct']:5.1f}% "
              f"reg {s['registers']:.0f} smem {s['smem_per_block']/1024:.0f}K waves {s['waves_per_sm']:.2f} "
              f"{s['tflops']:6.1f}TF/s {s['flop_per_byte'] or 0:6.0f}F/B  {[(n, round(v, 2)) for n, v in s['top_stalls'][:2]]}")
