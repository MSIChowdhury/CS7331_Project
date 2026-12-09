"""Analyses of the break-even model on committed data (2026-12-09; no GPU).

A1 closed form. For large M and K both GEMMs are compute-bound, the fixed costs vanish, and FP4 (pack + GEMM)
   ties FP16 when the arithmetic it saves equals the packing traffic per output column:
       N_inf = b_pack / (2 * B_pack * (1/P_16 - 1/P_low))          (M and K cancel)
   b_pack = bytes moved per packed value. Smaller K raises the break-even above N_inf, because FP16 is then
   bandwidth-bound and saves less; the full model gives that dependence.
A3 model to frame. Per detector, from the recorded GEMM calls and the 2026-11-16 timings: the backbone speedup the
   GEMMs allow with packing, with a free packer (GEMM alone), and the speedup needed to change the dominant stage.
A4 uncertainty. Measured break-even N per (M, K) in each of the three confirmation runs; points inside the sign margin.
R1 packer. The packer's achieved bandwidth against a plain copy (cal-none.json), and N_inf for an ideal packer that
   runs at copy bandwidth, reading FP32 (4.5625 B/value) or FP16 (2.5625 B/value).
R4 work-weighted widths. Our four detectors: the share of FP16 GEMM time (recorded calls x measured medians) on calls
   where measured FP4 pack+GEMM is slower than FP16. All census detectors: the share of weights (in x out x kernel
   area, a proxy for work per output position) in layers with out <= 256 and below the measured break-even 436.
A5 batching. Batching only grows M; the FP4 speedup at the largest M swept, for N <= 512.

  python -m scripts.breakeven_analysis --output experiments/phase_b/2026-12-09-breakeven-generality/analysis.txt
"""
import argparse
import collections
import glob
import json
import math
from pathlib import Path
import statistics
from scripts import fp4_breakeven_model as fm
from scripts.render_fp4_breakeven import CONFIGS, D, GEMMS_PER_FORWARD, medians, phase_b_backbone

STAGES = {  # FP16* stage shares (%) on the 200 sweep frames, as plotted in Figure 2 (render_active_study data)
    "pointpillars_kitti": {"preprocess": 30.9, "encode": 7.1, "backbone": 46.6, "head_nms": 14.3},
    "second_kitti": {"preprocess": 15.1, "encode": 0.2, "backbone": 71.6, "head_nms": 9.0},
    "pointpillars_nuscenes": {"preprocess": 38.4, "encode": 3.9, "backbone": 12.8, "head_nms": 41.3},
    "dsvt_kitti": {"preprocess": 5.0, "encode": 2.7, "backbone": 84.5, "head_nms": 6.9}}


def n_inf(params, low, conv, b_pack):
    p = {k: math.exp(v[2]) for k, v in params.items() if k in ("fp16_mm", low)}
    b = math.exp(params[conv][1])
    return b_pack / (2 * b * (1 / p["fp16_mm"] - 1 / p[low]))


def a1(lines):
    base = json.loads((D / "prediction.json").read_text())
    lines.append("A1 closed form N_inf = b_pack / (2 B_pack (1/P16 - 1/Plow)), large M and K")
    lines.append(f"  2026-11-16 fit (default clocks): FP4 N_inf = {n_inf(base['parameters_log'], 'fp4_gemm', 'fp4_pack', 4.5625):.0f}"
                 f"; full model at the held-out (M, K): " + ", ".join(f"{k} {v:.0f}" for k, v in base["predicted_breakeven_n"].items()))
    out = Path("experiments/phase_b/2026-12-09-breakeven-generality")
    for s in ("none", "mem", "sm", "both", "e1b-none", "e1b-mem", "e1b-sm", "e1b-both"):
        f = out / f"pred-{s}.json"
        if f.exists():
            p = json.loads(f.read_text())
            lines.append(f"  E1 {s:8s}: N_inf {n_inf(p['parameters_log'], 'fp4_gemm', 'fp4_pack', 4.5625):.0f}; full model "
                         + ", ".join(f"{k} {v and round(v)}" for k, v in p["predicted_breakeven_n"].items()))
    for fmt in ("int8", "fp8"):
        f = out / f"pred-formats-{fmt}.json"
        if f.exists():
            p = json.loads(f.read_text())
            lines.append(f"  E2 {fmt:5s}: N_inf {n_inf(p['parameters_log'], fmt + '_gemm', 'quant_' + fmt, 5):.0f}; full model "
                         + ", ".join(f"{k} {v and round(v)}" for k, v in p["predicted_breakeven_n"].items()))


def a3(lines):
    data = medians(sorted(glob.glob(str(D / "confirm-*.json"))))
    t = lambda s, key: statistics.median(data[s][key])
    lines.append("A3 model to frame (per backbone forward; FP16* backbone from Phase B)")
    for config in CONFIGS:
        record = json.loads((D / f"shapes-{config}.json").read_text())
        calls = collections.Counter(tuple(c) for f in record["frames"] for c in f["calls"])
        forwards = sum(calls.values()) / GEMMS_PER_FORWARD[config]
        g16, g4, g4p = (sum(c * t(s, key) for s, c in calls.items()) / forwards for key in ("fp16_mm", "fp4_gemm", "fp4_pack_gemm"))
        _, b16, _ = phase_b_backbone(config)
        rest = b16 - g16
        with_pack, free_pack = b16 / (rest + g4p), b16 / (rest + g4)
        sh = STAGES[config]
        top = max(sh, key=sh.get)
        need = sh["backbone"] / max(v for k, v in sh.items() if k != "backbone") if top == "backbone" else None
        lines.append(f"  {config:22s} GEMMs {g16:.2f} of {b16:.2f} ms backbone ({100 * g16 / b16:.0f}%); backbone speedup "
                     f"with packing {with_pack:.2f}x, free packing {free_pack:.2f}x; needed to move the bottleneck "
                     + (f"{need:.2f}x" if need else f"none: {top} dominates, a faster backbone cannot move it"))


def e3(lines):
    """Post hoc (the chain data predate this analysis): the model with packing removed vs measured chain kernels."""
    chains = json.loads(Path("experiments/phase_b/2026-12-03-iiswc/a5-kernel/headless/a5_results.json").read_text())["chains"]
    p = json.loads((D / "prediction.json").read_text())["parameters_log"]
    c4, b4, p4 = (math.exp(x) for x in p["fp4_gemm"])
    c16, b16, p16 = (math.exp(x) for x in p["fp16_mm"])
    agg = collections.defaultdict(lambda: collections.defaultdict(float))
    for name, impls in chains.items():
        for impl, r in impls.items():
            a = agg[name.split("/")[0]]
            a[impl] += r["conv_ns"] / 1e6
            a["flops"] = a.get("flops", 0) + (r["tflops"] * r["conv_ns"] * 1e3 if impl == "packed_fp4" else 0)
            a["kernels"] += r["conv_kernels"] if impl == "packed_fp4" else 0
            a["bytes_" + impl] += r["dram_bytes"]
    lines.append("E3 (post hoc) chains with packing removed: model ceiling vs measured conv time (ms; FP16 = TensorRT)")
    for cfg, a in agg.items():
        t4 = a["kernels"] * c4 + max(a["bytes_packed_fp4"] / b4, a["flops"] / p4)
        t16 = a["kernels"] * c16 + max(a["bytes_trt_fp16"] / b16, a["flops"] / p16)
        lines.append(f"  {cfg:22s} model FP4 {t4:.3f} FP16 {t16:.3f} ({t16 / t4:.2f}x) | measured ours {a['packed_fp4']:.3f} "
                     f"({a['trt_fp16'] / a['packed_fp4']:.2f}x vs TRT FP16 {a['trt_fp16']:.3f}), CUTLASS conv "
                     f"{a['cutlass_conv']:.3f} ({a['trt_fp16'] / a['cutlass_conv']:.2f}x); ours reaches "
                     f"{100 * t4 / a['packed_fp4']:.0f}% of the model's speed, CUTLASS {100 * t4 / a['cutlass_conv']:.0f}%")


def a4(lines):
    pred = json.loads((D / "prediction.json").read_text())
    lines.append("A4 measured break-even N per (M, K), each confirmation run (predicted in brackets)")
    for run in sorted(glob.glob(str(D / "confirm-*.json"))):
        rows = [r for r in json.loads(Path(run).read_text())["rows"] if r["held_out"]]
        per = []
        for mk, p in pred["predicted_breakeven_n"].items():
            m, k = map(int, mk.split(","))
            curve = [(r["n"], r["fp16_mm"]["cuda_median_ms"] / r["fp4_pack_gemm"]["cuda_median_ms"]) for r in rows if r["m"] == m and r["k"] == k]
            b = fm.breakeven_n(curve)
            per.append(f"{mk} {b and round(b)} [{round(p)}]")
        lines.append(f"  {Path(run).name}: " + "; ".join(per))
    unclear = [k for k, v in pred["predicted_speedup"].items() if abs(v - 1) < pred["criteria"]["sign_margin"]]
    lines.append(f"  'clear' = predicted speedup at least {pred['criteria']['sign_margin']:.2f} away from 1x; "
                 f"{len(unclear)} of {len(pred['predicted_speedup'])} points are not: " + "; ".join(unclear))


def r1(lines):
    out = Path("experiments/phase_b/2026-12-09-breakeven-generality")
    cal = json.loads((out / "cal-none.json").read_text())
    copy, pack, p16, p4 = (cal[k] for k in ("copy_bytes_per_ms", "pack_bytes_per_ms", "fp16_flops_per_ms", "fp4_flops_per_ms"))
    ratio = pack / copy
    n_inf_fit = n_inf(json.loads((D / "prediction.json").read_text())["parameters_log"], "fp4_gemm", "fp4_pack", 4.5625)
    lines.append(f"R1 packer runs at {pack / 1e6:.0f} GB/s = {100 * ratio:.0f}% of copy ({copy / 1e6:.0f} GB/s). Scaling the fitted "
                 f"N_inf ({n_inf_fit:.0f}) to an ideal packer at copy bandwidth: FP32 input {n_inf_fit * ratio:.0f}, FP16 input "
                 f"{n_inf_fit * ratio * 2.5625 / 4.5625:.0f} (bytes-only; X6 measured the FP16-input packer at 265-324)")


def r4(lines):
    data = medians(sorted(glob.glob(str(D / "confirm-*.json"))))
    t = lambda s, key: statistics.median(data[s][key])
    lines.append("R4 work-weighted widths")
    for config in CONFIGS:
        calls = collections.Counter(tuple(c) for f in json.loads((D / f"shapes-{config}.json").read_text())["frames"] for c in f["calls"])
        total = sum(c * t(s, "fp16_mm") for s, c in calls.items())
        lose = sum(c * t(s, "fp16_mm") for s, c in calls.items() if t(s, "fp4_pack_gemm") > t(s, "fp16_mm"))
        lines.append(f"  {config:22s} {100 * lose / total:.1f}% of FP16 GEMM time is on calls where FP4 pack+GEMM is slower")
    census = json.loads(Path("experiments/phase_b/2026-12-09-breakeven-generality/width_census.json").read_text())["layers"]
    conv = [r for rows in census.values() for r in rows if "Transpose" not in r["kind"] and "Inverse" not in r["kind"]]
    w = lambda r: r["in"] * r["out"] * r["area"]
    total = sum(map(w, conv))
    for cut in (256, 435):
        lines.append(f"  census: {100 * sum(w(r) for r in conv if r['out'] <= cut) / total:.1f}% of weights in layers with out <= {cut} "
                     f"({len(conv)} layers, {len(census)} detectors)")
    per = [sum(w(r) for r in rows if r["out"] <= 256 and "Transpose" not in r["kind"]) / max(1, sum(w(r) for r in rows if "Transpose" not in r["kind"])) for rows in census.values()]
    lines.append(f"  census per detector, weight share out <= 256: min {100 * min(per):.0f}%, median {100 * statistics.median(per):.0f}%")


def a5(lines):
    rows = json.loads((D / "sweep.json").read_text())["rows"]
    top = {}
    for r in rows:
        if r["n"] <= 512:
            key = (r["n"], r["k"])
            if key not in top or r["m"] > top[key]["m"]:
                top[key] = r
    s = [r["speedup_pack_gemm_vs_fp16"] for r in top.values()]
    lines.append(f"A5 batching: at the largest M swept for each (N, K) with N <= 512, FP4 pack+GEMM is "
                 f"{min(s):.2f}-{max(s):.2f}x FP16* over {len(s)} (N, K) pairs (M up to {max(r['m'] for r in top.values())})")


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = []
    for step in (a1, r1, a3, e3, a4, r4, a5):
        step(lines)
    text = "\n".join(lines)
    print(text)
    args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
