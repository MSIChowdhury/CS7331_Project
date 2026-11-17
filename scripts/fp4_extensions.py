"""FP4 break-even extensions (approved 2026-11-17): does the width break-even survive a better FP4 path?

Pre-declared claims (predictions written by `predict` and committed before `measure` runs):
  X1 fused output   A GEMM whose epilogue writes NVFP4 + E4M3 scales (CUTLASS 79b-style, SM120) removes the separate
                    packing pass. Claim: fused FP4 beats FP16* on every measured shape, so the width break-even
                    disappears. Model: the committed roofline FP4-GEMM fit with FP4 output bytes, no refit.
  X2 grouping       DSVT's query and key projections read the same activation. Claim: packing it once and running one
                    N = 384 GEMM raises unfused FP4 toward but not above FP16* (still below the break-even).
  X3 weight-only    Analytic bound only (no W4A16 kernel exists here): with weights stored in FP4 and activations in
                    FP16, the FP16* roofline with 0.5625 B per weight bounds the gain. Claim: under 10% call-weighted,
                    because LiDAR GEMMs move activations, not weights.

  predict --output P          write predictions from experiments/phase_b/2026-11-16-fp4-breakeven/prediction.json
  measure --output R          time FP16* mm, unfused pack+GEMM, GEMM only, fused GEMM, the X2 group, and check that a
                              fused output is a valid NVFP4 input for the next GEMM (two-layer chain vs FP32 reference)
  check --prediction P --runs R1 R2 R3 --output T
Timing as Phase B: CUDA events, 10 warmups, 100 repeats, medians, one pinned core, TF32 off.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import time
import numpy as np

BASE = Path("experiments/phase_b/2026-11-16-fp4-breakeven")
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
GRID_N = (32, 64, 128, 192, 256, 384, 512, 1024)
GRID_K = (256, 1152)
GRID_M = (16384, 65536)
CRITERIA = {"sign_margin": 0.15, "median_ratio_error": 1.25, "x3_bound": 0.10}
BYTES = {"fp16_mm": lambda m, n, k, wb=2: 2 * m * k + wb * n * k + 2 * m * n,
         "fp4_gemm": lambda m, n, k: 0.5625 * (m * k + n * k) + 2 * m * n,
         "fp4_fused": lambda m, n, k: 0.5625 * (m * k + n * k) + 0.5625 * m * n,
         "fp4_pack": lambda m, n, k: 4.5625 * m * k}


def t_model(params, kernel, m, n, k, bytes_=None):
    c, bandwidth, peak = np.exp(params)
    b = BYTES[kernel](m, n, k) if bytes_ is None else bytes_
    flops = 0 if kernel == "fp4_pack" else 2 * m * n * k
    return float(c + max(b / bandwidth, flops / peak if flops else 0.0))


def real_calls():
    calls = {}
    for config in CONFIGS:
        record = json.loads((BASE / f"shapes-{config}.json").read_text())
        calls[config] = Counter(tuple(c) for f in record["frames"] for c in f["calls"])
    return calls


def predict(args):
    fitted = json.loads((BASE / "prediction.json").read_text())["parameters_log"]
    gemm = lambda m, n, k: t_model(fitted["fp4_gemm"], "fp4_gemm", m, n, k, BYTES["fp4_fused"](m, n, k))
    fp16 = lambda m, n, k: t_model(fitted["fp16_mm"], "fp16_mm", m, n, k)
    pack = lambda m, n, k: t_model(fitted["fp4_pack"], "fp4_pack", m, n, k)
    unfused = lambda m, n, k: pack(m, n, k) + t_model(fitted["fp4_gemm"], "fp4_gemm", m, n, k)
    calls = real_calls()
    observed = sorted({s for c in calls.values() for s in c if s[1] % 32 == 0})
    grid = [(m, n, k) for n in GRID_N for k in GRID_K for m in GRID_M]
    points = sorted(set(observed) | set(grid))
    weighted = {}
    for config, counter in calls.items():
        usable = {s: c for s, c in counter.items() if s[1] % 32 == 0}
        total = lambda f: sum(c * f(*s) for s, c in usable.items())
        w4 = lambda m, n, k: t_model(fitted["fp16_mm"], "fp16_mm", m, n, k, BYTES["fp16_mm"](m, n, k, wb=0.5625))
        weighted[config] = {"fused_vs_fp16": total(fp16) / total(gemm), "unfused_vs_fp16": total(fp16) / total(unfused),
                            "x3_weight_only_bound": total(fp16) / total(w4) - 1,
                            "calls_excluded_n_not_multiple_of_32": sum(c for s, c in counter.items() if s[1] % 32)}
    qk = sorted({m for (m, n, k) in calls["dsvt_kitti"] if (n, k) == (192, 192)})
    x2 = {str(m): {"separate_unfused": 2 * fp16(m, 192, 192) / (2 * unfused(m, 192, 192)),
                   "grouped_unfused": fp16(m, 384, 192) / unfused(m, 384, 192),
                   "grouped_fused": fp16(m, 384, 192) / gemm(m, 384, 192)} for m in qk}
    record = {"kind": "fp4_extensions_prediction", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "parameters_from": str(BASE / "prediction.json"), "criteria": CRITERIA, "points": points,
              "x1_predicted_fused_speedup": {f"{m},{n},{k}": fp16(m, n, k) / gemm(m, n, k) for m, n, k in points},
              "x1_predicted_unfused_speedup": {f"{m},{n},{k}": fp16(m, n, k) / unfused(m, n, k) for m, n, k in points},
              "call_weighted": weighted, "x2_dsvt_query_key": x2,
              "confirmed_if": "X1: (1) fused S > 1 on every point with |S_pred - 1| >= sign_margin, (2) median "
                              "measured/predicted ratio error <= median_ratio_error. X2: grouped unfused S rises over "
                              "separate unfused S and stays < 1 at every DSVT M. X3: the call-weighted bound is below "
                              "x3_bound for every configuration (analytic, not measured)."}
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"call_weighted": weighted, "x2_first": x2[str(qk[0])], "x2_last": x2[str(qk[-1])],
                      "min_fused_pred": min(record["x1_predicted_fused_speedup"].values())}, indent=1))


def load_fused():
    from torch.utils.cpp_extension import load
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    cache = Path("experiments/phase_b/2026-11-17-fp4-extensions/cache")
    cache.mkdir(parents=True, exist_ok=True)
    return load(name="bmq_nvfp4_fused_sm120", sources=["src/pipeline/native/nvfp4_fused.cpp", "src/pipeline/native/nvfp4_fused.cu"],
                build_directory=str(cache), extra_include_paths=["/opt/cutlass/include", "/opt/cutlass/tools/util/include"],
                extra_cflags=["-O2"], extra_cuda_cflags=["-O2", "--expt-relaxed-constexpr", "-gencode=arch=compute_120a,code=sm_120a"])


def measure(args):
    import torch
    from scripts.fp4_breakeven import E2M1_MAX, E4M3_MAX, setup, timed
    from src.pipeline.fast_lowering import load_cached_fp4
    setup(args.core)
    packed, fused = load_cached_fp4(), load_fused()
    prediction = json.loads(args.prediction.read_text())
    deadline = time.monotonic() + 4 * 3600
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    glob = lambda x: float(x.abs().max()) / (E2M1_MAX * E4M3_MAX)

    def operands(m, n, k):
        a = torch.randn(m, k, device="cuda", generator=gen)
        w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
        ga, gw = glob(a), glob(w)
        pa, sa, ra = packed.pack(a, m, n, True, ga, True)
        pw, sw, rw = packed.pack(w, m, n, False, gw, True)
        return a, w, ga, gw, pa, sa, ra, pw, sw, rw

    # Chain check: a fused output must be a valid NVFP4 A operand for the next GEMM (same scale layout).
    chain = []
    with torch.inference_mode():
        for m, n, k, n2 in ((4096, 256, 256, 128), (16608, 192, 192, 384), (8192, 512, 1152, 256)):
            a, w, ga, gw, pa, sa, ra, pw, sw, rw = operands(m, n, k)
            ref1 = ra @ rw.t()
            g1 = float(ref1.abs().max()) / (E2M1_MAX * E4M3_MAX)
            norm = torch.tensor([1.0 / g1], device="cuda")
            d, sfd = fused.fused_gemm(pa, sa, pw, sw, norm, m, n, k, ga * gw)
            w2 = torch.randn(n2, n, device="cuda", generator=gen) * 0.05
            g2 = glob(w2)
            pw2, sw2, rw2 = packed.pack(w2, m, n2, False, g2, True)
            assert sfd.numel() == fused.input_scale_bytes(m, n2, n, True), "output scale layout differs from input"
            out = packed.gemm(d, sfd, pw2, sw2, m, n2, n, g1 * g2).float()
            ref2 = ref1 @ rw2.t()
            chain.append({"m": m, "n": n, "k": k, "n2": n2,
                          "relative_error": float((out - ref2).norm() / ref2.norm())})
    rows = []
    with torch.inference_mode():
        for index, key in enumerate(prediction["points"]):
            m, n, k = key
            a, w, ga, gw, pa, sa, ra, pw, sw, rw = operands(m, n, k)
            a16, w16 = a.half(), w.t().contiguous().half()
            norm = torch.tensor([E2M1_MAX * E4M3_MAX / float(ra.abs().max() * rw.abs().max() * k ** .5)], device="cuda")
            row = {"m": m, "n": n, "k": k,
                   "fp16_mm": timed(lambda: torch.mm(a16, w16), deadline),
                   "fp4_gemm": timed(lambda: packed.gemm(pa, sa, pw, sw, m, n, k, ga * gw), deadline),
                   "fp4_pack_gemm": timed(lambda: packed.gemm(*packed.pack(a, m, n, True, ga, False)[:2], pw, sw, m, n, k, ga * gw), deadline),
                   "fp4_fused": timed(lambda: fused.fused_gemm(pa, sa, pw, sw, norm, m, n, k, ga * gw), deadline)}
            for name in ("fp4_fused", "fp4_pack_gemm", "fp4_gemm"):
                row["speedup_" + name] = row["fp16_mm"]["cuda_median_ms"] / row[name]["cuda_median_ms"]
            rows.append(row)
            del a, w, pa, sa, ra, pw, sw, rw, a16, w16
            print(f"[{index + 1}/{len(prediction['points'])}] M={m} N={n} K={k} fused {row['speedup_fp4_fused']:.2f}x "
                  f"unfused {row['speedup_fp4_pack_gemm']:.2f}x", flush=True)
    group = []
    with torch.inference_mode():
        for key in prediction["x2_dsvt_query_key"]:
            m = int(key)
            x = torch.randn(m, 192, device="cuda", generator=gen)
            wq, wk = (torch.randn(192, 192, device="cuda", generator=gen) * 0.05 for _ in range(2))
            wqk = torch.cat([wq, wk])
            gx, g1, g2 = glob(x), glob(wq), glob(wqk)
            pq, sq, _ = packed.pack(wq, m, 192, False, g1, False)
            pqk, sqk, _ = packed.pack(wqk, m, 384, False, g2, False)
            x16, wq16, wqk16 = x.half(), wq.t().contiguous().half(), wqk.t().contiguous().half()
            def separate():  # each projection packs its own copy of the input, as the current FP4 path does
                for _ in range(2):
                    packed.gemm(*packed.pack(x, m, 192, True, gx, False)[:2], pq, sq, m, 192, 192, gx * g1)
            def separate16():
                for _ in range(2):
                    torch.mm(x16, wq16)
            entry = {"m": m, "separate_fp16": timed(separate16, deadline), "separate_unfused": timed(separate, deadline),
                     "grouped_fp16": timed(lambda: torch.mm(x16, wqk16), deadline),
                     "grouped_unfused": timed(lambda: packed.gemm(*packed.pack(x, m, 384, True, gx, False)[:2], pqk, sqk, m, 384, 192, gx * g2), deadline)}
            entry["speedup_separate_unfused"] = entry["separate_fp16"]["cuda_median_ms"] / entry["separate_unfused"]["cuda_median_ms"]
            entry["speedup_grouped_unfused"] = entry["grouped_fp16"]["cuda_median_ms"] / entry["grouped_unfused"]["cuda_median_ms"]
            entry["speedup_grouped_unfused_vs_separate_fp16"] = entry["separate_fp16"]["cuda_median_ms"] / entry["grouped_unfused"]["cuda_median_ms"]
            group.append(entry)
            print(f"X2 M={m} separate {entry['speedup_separate_unfused']:.2f}x grouped {entry['speedup_grouped_unfused']:.2f}x", flush=True)
    record = {"kind": "fp4_extensions_run", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "gpu": torch.cuda.get_device_name(), "seed": args.seed, "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "chain_check": chain, "rows": rows, "x2": group}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print("chain relative errors:", [round(c["relative_error"], 3) for c in chain])


def check(args):
    prediction = json.loads(args.prediction.read_text())
    runs = [json.loads(Path(r).read_text()) for r in args.runs]
    c = prediction["criteria"]
    med = lambda values: statistics.median(values)
    measured = {}
    for run in runs:
        for r in run["rows"]:
            measured.setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(r)
    signs, ratios, lines, below = [], [], [], []
    for key, predicted in prediction["x1_predicted_fused_speedup"].items():
        s = med([r["speedup_fp4_fused"] for r in measured[key]])
        u = med([r["speedup_fp4_pack_gemm"] for r in measured[key]])
        ratios.append(abs(math.log(s / predicted)))
        if abs(predicted - 1) >= c["sign_margin"]:
            signs.append((predicted > 1) == (s > 1))
        if s <= 1:
            below.append(key)
        lines.append(f"  M,N,K={key:18s} fused predicted {predicted:.2f}x measured {s:.2f}x | unfused measured {u:.2f}x")
    from scripts.render_fp4_breakeven import GEMMS_PER_FORWARD  # same per-forward accounting as pipeline_link.txt
    calls = real_calls()
    weighted = {}
    for config, counter in calls.items():
        forwards = sum(counter.values()) / GEMMS_PER_FORWARD[config]
        usable = {f"{m},{n},{k}": cnt for (m, n, k), cnt in counter.items() if n % 32 == 0}
        t = lambda name: sum(cnt * med([r[name]["cuda_median_ms"] for r in measured[key]]) for key, cnt in usable.items())
        weighted[config] = {"fused": t("fp16_mm") / t("fp4_fused"), "unfused": t("fp16_mm") / t("fp4_pack_gemm"),
                            "gemm_only": t("fp16_mm") / t("fp4_gemm"),
                            "fused_minus_fp16_ms_per_forward": (t("fp4_fused") - t("fp16_mm")) / forwards,
                            "unfused_minus_fp16_ms_per_forward": (t("fp4_pack_gemm") - t("fp16_mm")) / forwards}
    x2 = {}
    for run in runs:
        for e in run["x2"]:
            x2.setdefault(e["m"], []).append(e)
    x2_ok = all(med([e["speedup_grouped_unfused"] for e in es]) > med([e["speedup_separate_unfused"] for e in es])
                and med([e["speedup_grouped_unfused"] for e in es]) < 1 for es in x2.values())
    x3 = {k: v["x3_weight_only_bound"] for k, v in prediction["call_weighted"].items()}
    c1, c2 = all(signs), math.exp(med(ratios)) <= c["median_ratio_error"]
    chain = [round(x["relative_error"], 4) for run in runs for x in run["chain_check"]]
    out = ["FP4 extensions: median over runs", *lines,
           f"X1 (1) fused S > 1 on {sum(signs)}/{len(signs)} decided points: {'pass' if c1 else 'FAIL'}"
           + (f" (at or below 1: {', '.join(below)})" if below else ""),
           f"X1 (2) median ratio error {math.exp(med(ratios)):.3f} (<= {c['median_ratio_error']}): {'pass' if c2 else 'FAIL'}",
           "X1 call-weighted over the real LiDAR GEMMs (5 frames; N % 32 != 0 excluded; per forward as pipeline_link.txt):",
           *[f"  {k:22s} fused {v['fused']:.2f}x, unfused {v['unfused']:.2f}x, GEMM only {v['gemm_only']:.2f}x; "
             f"per forward fused {v['fused_minus_fp16_ms_per_forward']:+.2f} ms, unfused {v['unfused_minus_fp16_ms_per_forward']:+.2f} ms vs FP16*"
             for k, v in weighted.items()],
           "X2 DSVT query+key (median speedup vs FP16* doing the same work): " + "; ".join(
               f"M={m} separate {med([e['speedup_separate_unfused'] for e in es]):.2f}x grouped "
               f"{med([e['speedup_grouped_unfused'] for e in es]):.2f}x" for m, es in sorted(x2.items())),
           f"X2 grouped rises and stays below 1 at every M: {'pass' if x2_ok else 'FAIL'}",
           "X3 analytic weight-only bound (call-weighted): " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in x3.items())
           + f": {'pass' if all(v < c['x3_bound'] for v in x3.values()) else 'FAIL'}",
           f"Chain check relative error (fused output fed to the next GEMM): {chain}",
           f"X1 CONFIRMED: {c1 and c2}"]
    text = "\n".join(out)
    print(text)
    args.output.write_text(text + "\n")
    (args.output.parent / "weighted.json").write_text(json.dumps(weighted, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("predict"); p.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("measure"); m.add_argument("--prediction", type=Path, required=True)
    m.add_argument("--output", type=Path, required=True); m.add_argument("--core", type=int, default=2)
    m.add_argument("--seed", type=int, default=7331)
    c = sub.add_parser("check"); c.add_argument("--prediction", type=Path, required=True)
    c.add_argument("--runs", nargs="+", required=True); c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "measure" and args.output.exists():
        raise FileExistsError(args.output)
    {"predict": predict, "measure": measure, "check": check}[args.mode](args)


if __name__ == "__main__":
    main()
