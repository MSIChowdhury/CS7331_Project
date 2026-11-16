"""Roofline model of the FP4 break-even, fitted before the held-out confirmation (pre-declared 2026-11-16).

Per kernel: t = c + max(bytes / B, flops / P), three parameters fitted in log time on the first sweep only.
  FP16* mm   bytes = 2MK + 2NK + 2MN                  (FP16 in, FP16 out)
  FP4 GEMM   bytes = 0.5625(MK + NK) + 2MN             (E2M1 + E4M3 scales in, BF16 out)
  FP4 pack   bytes = 4.5625 MK, flops = 0              (FP32 read, E2M1 + scale write)
Speedup S = t_fp16 / (t_pack + t_gemm4).

  predict --sweep S --output prediction.json   fit, then predict S and the break-even N at held-out shapes
  check --prediction P --runs R1 R2 R3          score the held-out runs against the pre-declared criteria
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import numpy as np
from scipy.optimize import least_squares

KERNELS = {"fp16_mm": lambda m, n, k: (2 * m * k + 2 * n * k + 2 * m * n, 2 * m * n * k),
           "fp4_gemm": lambda m, n, k: (0.5625 * (m * k + n * k) + 2 * m * n, 2 * m * n * k),
           "fp4_pack": lambda m, n, k: (4.5625 * m * k, 0)}
HELD_OUT_N = (192, 320, 384, 640, 768, 896, 1280, 1536, 3072)  # no swept (N, K) pair uses these widths
HELD_OUT_K = (256, 1152)
HELD_OUT_M = (16384, 65536)
CRITERIA = {"sign_margin": 0.15, "median_ratio_error": 1.25, "breakeven_factor": 1.5}


def model(params, kernel, m, n, k):
    c, bandwidth, peak = np.exp(params)  # ms, bytes/ms, flops/ms
    bytes_, flops = KERNELS[kernel](m, n, k)
    return c + max(bytes_ / bandwidth, flops / peak if flops else 0.0)


def fit(rows, kernel):
    times = [(r["m"], r["n"], r["k"], r[kernel]["cuda_median_ms"]) for r in rows]
    residual = lambda p: [math.log(model(p, kernel, m, n, k) / t) for m, n, k, t in times]
    start = np.log([0.005, 5e8, 1e11])
    result = least_squares(residual, start)
    errors = np.abs(result.fun)
    return result.x.tolist(), float(np.exp(np.median(errors)))


def speedup(params, m, n, k):
    return model(params["fp16_mm"], "fp16_mm", m, n, k) / (
        model(params["fp4_pack"], "fp4_pack", m, n, k) + model(params["fp4_gemm"], "fp4_gemm", m, n, k))


def breakeven_n(curve):
    """Smallest N where S crosses 1, interpolated in log N; None if S never crosses."""
    curve = sorted(curve)
    for (n0, s0), (n1, s1) in zip(curve, curve[1:]):
        if s0 < 1 <= s1:
            return math.exp(math.log(n0) + (math.log(n1) - math.log(n0)) * (1 - s0) / (s1 - s0))
    return None


def predict(args):
    rows = json.loads(args.sweep.read_text())["rows"]
    params, fit_error = {}, {}
    for kernel in KERNELS:
        params[kernel], fit_error[kernel] = fit(rows, kernel)
    in_sample = [speedup(params, r["m"], r["n"], r["k"]) / (r["fp16_mm"]["cuda_median_ms"] / r["fp4_pack_gemm"]["cuda_median_ms"])
                 for r in rows]
    held_out = [(m, n, k) for n in HELD_OUT_N for k in HELD_OUT_K for m in HELD_OUT_M]
    seen = {(r["n"], r["k"]) for r in rows}
    assert not seen & {(n, k) for _, n, k in held_out}, "held-out (N, K) pairs must be unseen"
    dense = range(64, 8193, 64)
    record = {"kind": "fp4_breakeven_prediction", "fitted_on": str(args.sweep), "parameters_log": params,
              "fit_median_time_ratio_error": fit_error,
              "in_sample_speedup_median_ratio_error": float(np.exp(np.median(np.abs(np.log(in_sample))))),
              "criteria": CRITERIA, "held_out": held_out,
              "predicted_speedup": {f"{m},{n},{k}": speedup(params, m, n, k) for m, n, k in held_out},
              "predicted_breakeven_n": {f"{m},{k}": breakeven_n([(n, speedup(params, m, n, k)) for n in dense])
                                        for k in HELD_OUT_K for m in HELD_OUT_M},
              "confirmed_if": "all three: (1) sign of S-1 right on every held-out point with |S_pred-1| >= sign_margin; "
                              "(2) median S_meas/S_pred ratio error <= median_ratio_error; (3) measured break-even N "
                              "(interpolated over HELD_OUT_N) within breakeven_factor of predicted, for every (M, K)"}
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("fit_median_time_ratio_error", "in_sample_speedup_median_ratio_error",
                                             "predicted_breakeven_n")}, indent=1))


def check(args):
    prediction = json.loads(args.prediction.read_text())
    measured = {}
    for run in args.runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            if r["held_out"]:
                measured.setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(
                    r["fp16_mm"]["cuda_median_ms"] / r["fp4_pack_gemm"]["cuda_median_ms"])
    c = prediction["criteria"]
    lines, signs, ratios = [], [], []
    for key, predicted in prediction["predicted_speedup"].items():
        values = measured[key]
        s = statistics.median(values)
        ratios.append(abs(math.log(s / predicted)))
        decided = abs(predicted - 1) >= c["sign_margin"]
        if decided:
            signs.append((predicted > 1) == (s > 1))
        lines.append(f"  M,N,K={key:16s} predicted {predicted:.2f}x measured {s:.2f}x [{min(values):.2f}-{max(values):.2f}]"
                     + ("" if decided else "  (inside sign margin)") + ("" if not decided or signs[-1] else "  SIGN WRONG"))
    breakeven = {}
    for mk, predicted in prediction["predicted_breakeven_n"].items():
        m, k = mk.split(",")
        curve = [(int(key.split(",")[1]), statistics.median(v)) for key, v in measured.items()
                 if key.split(",")[0] == m and key.split(",")[2] == k]
        breakeven[mk] = (predicted, breakeven_n(curve))
    c1 = all(signs)
    c2 = math.exp(statistics.median(ratios)) <= c["median_ratio_error"]
    c3 = all(p and b and max(p, b) / min(p, b) <= c["breakeven_factor"] for p, b in breakeven.values())
    out = ["Held-out confirmation (median over runs, [min-max] across runs)"] + lines + [
        f"(1) sign right on {sum(signs)}/{len(signs)} decided points: {'pass' if c1 else 'FAIL'}",
        f"(2) median ratio error {math.exp(statistics.median(ratios)):.3f} (<= {c['median_ratio_error']}): {'pass' if c2 else 'FAIL'}",
        "(3) break-even N predicted vs measured: " + "; ".join(
            f"M,K={mk} {p and round(p)} vs {b and round(b)}" for mk, (p, b) in breakeven.items())
        + f": {'pass' if c3 else 'FAIL'}",
        f"CONFIRMED: {c1 and c2 and c3}"]
    text = "\n".join(out)
    print(text)
    args.output.write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("predict"); p.add_argument("--sweep", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("check"); c.add_argument("--prediction", type=Path, required=True)
    c.add_argument("--runs", nargs="+", required=True); c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predict(args) if args.mode == "predict" else check(args)


if __name__ == "__main__":
    main()
