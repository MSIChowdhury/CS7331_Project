"""Generality of the FP4 break-even width (pre-declared 2026-12-09, before any measurement below).

E1 (machine balance). Claim: the break-even output width N* of packing + low-precision GEMM scales with the
GPU's balance of arithmetic to bandwidth. On the one RTX 5080 we change that balance with locked clocks
(memory 7001 MHz halves bandwidth; SM 1500 MHz cuts arithmetic ~0.55x). Prediction rule, fixed here: take the
2026-11-16 fit (prediction.json, never refitted) and rescale each kernel by ratios measured in a calibration
run at the same setting against the default setting of the same session:
  B of fp16_mm, fp4_gemm  x copy-bandwidth ratio       B of fp4_pack  x pack-throughput ratio
  P of fp16_mm            x large FP16 GEMM ratio      P of fp4_gemm  x large FP4 GEMM ratio
  c (fixed cost)          / large FP16 GEMM ratio      (a GPU-side fixed cost scales with the SM clock)
E2 (formats). Claim: the same roofline model, fitted per kernel on a fit grid, predicts INT8 and FP8 GEMMs
with a separate per-tensor quantize pass (FP32 read + 1 B write = 5 B/value, one Triton kernel), and their
break-even width also lies above the LiDAR widths (N <= 256).
Scored with the 2026-11-16 criteria (sign on |S_pred-1| >= 0.15, median ratio error <= 1.25, break-even within
1.5x); E1 adds: (4) for every (M, K) the measured N* moves from the default setting in the predicted direction,
and the measured shift ratio is within 1.5x of the predicted shift ratio.

  calibrate --output C                        machine ratios at the current clocks
  predict-clock --calibration C --reference R --output P
  heldout --prediction P --output R [--formats]   time the held-out points (fp16 vs fp4 [or int8/fp8] paths)
  fit-formats --output F ; predict-formats --fit F --output P
  check --prediction P --runs R1 R2 R3 --output T [--path fp4_pack_gemm|int8_q_gemm|fp8_q_gemm] [--shift-from P0 R0...]
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
import numpy as np
import torch
import triton
import triton.language as tl
from scripts.fp4_breakeven import setup, timed, E2M1_MAX, E4M3_MAX
from scripts import fp4_breakeven_model as fm

BASE = json.loads(Path("experiments/phase_b/2026-11-16-fp4-breakeven/prediction.json").read_text())
HELD_N = tuple(sorted(fm.HELD_OUT_N + (96, 160, 4096, 6144)))  # extra widths: N* may move outside the old grid
HELD = [(m, n, k) for n in HELD_N for k in fm.HELD_OUT_K for m in fm.HELD_OUT_M]
# Amendments after E1 failed (declared before E1b and before any E2 held-out measurement):
# cuBLAS picks a slow FP16 kernel at N = 160 (0.26 ms vs 0.10 ms at N = 192), a baseline artefact, so E1b and E2 use
# the 2026-11-16 widths plus 4096 only. E1b also keeps the input in DRAM (>= 288 MB, L2 is 64 MB): in E1 the memory
# clock moved N* as predicted only at M,K = 65536,1152 (x2.29 vs x2.26) and barely where the input fits L2.
WIDTHS = tuple(sorted(fm.HELD_OUT_N + (4096,)))
POINTS = {"e1": HELD,
          "e1b": [(m, n, k) for n in WIDTHS for m, k in ((65536, 1152), (262144, 256), (262144, 1152))],
          "e2": [(m, n, k) for n in WIDTHS for k in fm.HELD_OUT_K for m in fm.HELD_OUT_M]}
FORMAT_KERNELS = {"int8_gemm": lambda m, n, k: (m * k + n * k + 4 * m * n, 2 * m * n * k),
                  "fp8_gemm": lambda m, n, k: (m * k + n * k + 2 * m * n, 2 * m * n * k),
                  "quant": lambda m, n, k: (5 * m * k, 0)}
fm.KERNELS.update(FORMAT_KERNELS)


@triton.jit
def _quant(x, y, n, inv, lo, hi, ROUND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n) * inv
    if ROUND:
        v = tl.extra.cuda.libdevice.rint(v)
    v = tl.minimum(tl.maximum(v, lo), hi)
    tl.store(y + i, v.to(y.dtype.element_ty), mask=i < n)


def quantize(x, out, inv, fmt):
    """One pass: FP32 read, 1-byte write, per-tensor scale (the study's quantize, fused)."""
    lo, hi, rnd = (-127.0, 127.0, True) if fmt == "int8" else (-448.0, 448.0, False)
    n = x.numel()
    _quant[(triton.cdiv(n, 4096),)](x, out, n, inv, lo, hi, ROUND=rnd, BLOCK=4096)
    return out


def clocks():
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    return q


def calibrate(args):
    from src.pipeline.fast_lowering import load_cached_fp4
    setup(2)
    ext = load_cached_fp4()
    deadline = time.monotonic() + 3600
    n = 2 ** 28
    big = torch.empty(n, device="cuda"); out = torch.empty_like(big)
    copy = timed(lambda: out.copy_(big), deadline)["cuda_median_ms"]
    del big, out
    m, k = 65536, 1152
    a = torch.randn(m, k, device="cuda")
    g = float(a.abs().max()) / (E2M1_MAX * E4M3_MAX)
    pack = timed(lambda: ext.pack(a, m, 256, True, g, False), deadline)["cuda_median_ms"]
    s = 8192
    x16 = torch.randn(s, s, device="cuda").half(); y16 = torch.randn(s, s, device="cuda").half().t()
    fp16 = timed(lambda: torch.mm(x16, y16), deadline)["cuda_median_ms"]
    xa = torch.randn(s, s, device="cuda"); wb = torch.randn(s, s, device="cuda") * 0.05
    ga, gb = float(xa.abs().max()) / (E2M1_MAX * E4M3_MAX), float(wb.abs().max()) / (E2M1_MAX * E4M3_MAX)
    pa, sa, _ = ext.pack(xa, s, s, True, ga, False); pw, sw, _ = ext.pack(wb, s, s, False, gb, False)
    fp4 = timed(lambda: ext.gemm(pa, sa, pw, sw, s, s, s, ga * gb), deadline)["cuda_median_ms"]
    record = {"kind": "breakeven_calibration", "setting": args.setting, "clocks_under_load_after": clocks(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "copy_bytes_per_ms": 8 * n / copy, "pack_bytes_per_ms": 4.5625 * m * k / pack,
              "fp16_flops_per_ms": 2 * s ** 3 / fp16, "fp4_flops_per_ms": 2 * s ** 3 / fp4}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


def scaled_params(cal, ref):
    r = {key: cal[key] / ref[key] for key in ("copy_bytes_per_ms", "pack_bytes_per_ms", "fp16_flops_per_ms", "fp4_flops_per_ms")}
    p = {k: list(v) for k, v in BASE["parameters_log"].items()}
    log = math.log
    for kernel, bw, peak in (("fp16_mm", "copy_bytes_per_ms", "fp16_flops_per_ms"),
                             ("fp4_gemm", "copy_bytes_per_ms", "fp4_flops_per_ms"),
                             ("fp4_pack", "pack_bytes_per_ms", None)):
        p[kernel][0] -= log(r["fp16_flops_per_ms"])
        p[kernel][1] += log(r[bw])
        if peak:
            p[kernel][2] += log(r[peak])
    return p, r


def speedup(params, m, n, k, low="fp4_gemm", conv="fp4_pack"):
    return fm.model(params["fp16_mm"], "fp16_mm", m, n, k) / (
        fm.model(params[conv], conv, m, n, k) + fm.model(params[low], low, m, n, k))


def write_prediction(path, params, extra, low="fp4_gemm", conv="fp4_pack", points=HELD):
    dense = [n for n in range(32, 8193, 16)]
    record = {"kind": "breakeven_generality_prediction", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "parameters_log": params, "criteria": fm.CRITERIA, "held_out": points,
              "predicted_speedup": {f"{m},{n},{k}": speedup(params, m, n, k, low, conv) for m, n, k in points},
              "predicted_breakeven_n": {f"{m},{k}": fm.breakeven_n([(n, speedup(params, m, n, k, low, conv)) for n in dense])
                                        for m, k in sorted({(m, k) for m, _, k in points})}, **extra}
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["predicted_breakeven_n"]))


def predict_clock(args):
    cal, ref = json.loads(args.calibration.read_text()), json.loads(args.reference.read_text())
    params, ratios = scaled_params(cal, ref)
    write_prediction(args.output, params, {"setting": cal["setting"], "ratios_vs_reference": ratios, "points": args.points,
                                           "calibration": str(args.calibration), "reference": str(args.reference)},
                     points=POINTS[args.points])


def operands(m, n, k, gen):
    a = torch.randn(m, k, device="cuda", generator=gen)
    w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
    return a, w


def time_point(m, n, k, gen, deadline, formats, ext=None):
    a, w = operands(m, n, k, gen)
    a16, w16 = a.half(), w.t().contiguous().half()
    row = {"m": m, "n": n, "k": k, "fp16_mm": timed(lambda: torch.mm(a16, w16), deadline)}
    if not formats:
        ag = float(a.abs().max()) / (E2M1_MAX * E4M3_MAX); wg = float(w.abs().max()) / (E2M1_MAX * E4M3_MAX)
        pw, sw, _ = ext.pack(w, m, n, False, wg, False)
        row["fp4_pack_gemm"] = timed(lambda: ext.gemm(*ext.pack(a, m, n, True, ag, False)[:2], pw, sw, m, n, k, ag * wg), deadline)
        return row
    inv = 127.0 / float(a.abs().max())
    one = torch.tensor(1.0, device="cuda")
    q8 = torch.empty(m, k, dtype=torch.int8, device="cuda"); f8 = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    wi = torch.round(w * 127 / float(w.abs().max())).to(torch.int8).t()
    wf = (w * 448 / float(w.abs().max())).to(torch.float8_e4m3fn).t()
    quantize(a, q8, inv, "int8"); quantize(a, f8, 448.0 / float(a.abs().max()), "fp8")
    row["quant_int8"] = timed(lambda: quantize(a, q8, inv, "int8"), deadline)
    row["int8_gemm"] = timed(lambda: torch._int_mm(q8, wi), deadline)
    row["int8_q_gemm"] = timed(lambda: torch._int_mm(quantize(a, q8, inv, "int8"), wi), deadline)
    row["quant_fp8"] = timed(lambda: quantize(a, f8, inv, "fp8"), deadline)
    row["fp8_gemm"] = timed(lambda: torch._scaled_mm(f8, wf, scale_a=one, scale_b=one, out_dtype=torch.bfloat16), deadline)
    row["fp8_q_gemm"] = timed(lambda: torch._scaled_mm(quantize(a, f8, inv, "fp8"), wf, scale_a=one, scale_b=one,
                                                       out_dtype=torch.bfloat16), deadline)
    return row


def run_points(points, output, formats, extra):
    setup(2)
    ext = None
    if not formats:
        from src.pipeline.fast_lowering import load_cached_fp4
        ext = load_cached_fp4()
    gen = torch.Generator(device="cuda").manual_seed(7331)
    deadline = time.monotonic() + 3 * 3600
    rows = []
    with torch.inference_mode():
        for i, (m, n, k) in enumerate(points):
            rows.append(time_point(m, n, k, gen, deadline, formats, ext))
            print(f"[{i + 1}/{len(points)}] {m},{n},{k}", flush=True)
            torch.cuda.empty_cache()
    record = {"kind": "breakeven_generality_timing", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "clocks_under_load_after": clocks(), "warmup": 10, "repeats": 100, "rows": rows, **extra}
    output.write_text(json.dumps(record, indent=2) + "\n")


def heldout(args):
    points = [tuple(p) for p in json.loads(args.prediction.read_text())["held_out"]]
    run_points(points, args.output, args.formats, {"prediction": str(args.prediction)})


def fit_grid():
    sweep = json.loads(Path(BASE["fitted_on"]).read_text())["rows"]
    nk = sorted({(r["n"], r["k"]) for r in sweep})
    return [(m, n, k) for n, k in nk for m in (2 ** e for e in range(8, 22, 2)) if m * k <= 2 ** 28 and m * n <= 2 ** 28]


def fit_formats(args):
    run_points(fit_grid(), args.output, True, {"grid": "2026-11-16 sweep (N, K) pairs x M = 2^8..2^20 step 4x"})


def predict_formats(args):
    rows = json.loads(args.fit.read_text())["rows"]
    params, err = {}, {}
    for kernel in ("fp16_mm", "int8_gemm", "fp8_gemm"):
        params[kernel], err[kernel] = fm.fit(rows, kernel)
    for fmt in ("int8", "fp8"):
        renamed = [dict(r, quant=r[f"quant_{fmt}"]) for r in rows]
        params[f"quant_{fmt}"], err[f"quant_{fmt}"] = fm.fit(renamed, "quant")
    fm.KERNELS["quant_int8"] = fm.KERNELS["quant_fp8"] = FORMAT_KERNELS["quant"]
    seen = {(r["n"], r["k"]) for r in rows}
    assert not seen & {(n, k) for _, n, k in POINTS["e2"]}, "held-out (N, K) pairs must be unseen"
    for fmt in ("int8", "fp8"):
        path = args.output.with_name(args.output.stem + f"-{fmt}.json")
        write_prediction(path, params, {"format": fmt, "fitted_on": str(args.fit), "fit_median_time_ratio_error": err},
                         low=f"{fmt}_gemm", conv=f"quant_{fmt}", points=POINTS["e2"])


def measured_breakeven(prediction, runs, path):
    measured = {}
    for run in runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            measured.setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(
                r["fp16_mm"]["cuda_median_ms"] / r[path]["cuda_median_ms"])
    out = {}
    for mk in prediction["predicted_breakeven_n"]:
        m, k = mk.split(",")
        curve = [(int(key.split(",")[1]), statistics.median(v)) for key, v in measured.items()
                 if key.split(",")[0] == m and key.split(",")[2] == k]
        out[mk] = fm.breakeven_n(curve)
    return measured, out


def check(args):
    prediction = json.loads(args.prediction.read_text())
    c = prediction["criteria"]
    measured, breakeven = measured_breakeven(prediction, args.runs, args.path)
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
    pairs = {mk: (p, breakeven[mk]) for mk, p in prediction["predicted_breakeven_n"].items()}
    c1 = all(signs)
    c2 = math.exp(statistics.median(ratios)) <= c["median_ratio_error"]
    c3 = all(p and b and max(p, b) / min(p, b) <= c["breakeven_factor"] for p, b in pairs.values())
    out = [f"Held-out check: {args.prediction} path {args.path} (median over runs, [min-max])"] + lines + [
        f"(1) sign right on {sum(signs)}/{len(signs)} decided points: {'pass' if c1 else 'FAIL'}",
        f"(2) median ratio error {math.exp(statistics.median(ratios)):.3f} (<= {c['median_ratio_error']}): {'pass' if c2 else 'FAIL'}",
        "(3) break-even N predicted vs measured: " + "; ".join(
            f"M,K={mk} {p and round(p)} vs {b and round(b)}" for mk, (p, b) in pairs.items()) + f": {'pass' if c3 else 'FAIL'}"]
    ok = c1 and c2 and c3
    if args.shift_from:
        p0 = json.loads(Path(args.shift_from[0]).read_text())
        _, b0 = measured_breakeven(p0, args.shift_from[1:], args.path)
        shifts, c4 = [], True
        for mk, (p, b) in pairs.items():
            pr, mr = (p / p0["predicted_breakeven_n"][mk]) if p else None, (b / b0[mk]) if b and b0[mk] else None
            good = bool(pr and mr and (pr > 1) == (mr > 1) and max(pr, mr) / min(pr, mr) <= c["breakeven_factor"])
            c4 &= good
            shifts.append(f"M,K={mk} predicted x{pr and round(pr, 2)} measured x{mr and round(mr, 2)}")
        out.append("(4) break-even shift vs default: " + "; ".join(shifts) + f": {'pass' if c4 else 'FAIL'}")
        ok &= c4
    out.append(f"CONFIRMED: {ok}")
    text = "\n".join(out)
    print(text)
    args.output.write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("calibrate"); p.add_argument("--setting", required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("predict-clock"); p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--points", choices=("e1", "e1b"), default="e1")
    p = sub.add_parser("heldout"); p.add_argument("--prediction", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--formats", action="store_true")
    p = sub.add_parser("fit-formats"); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("predict-formats"); p.add_argument("--fit", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("check"); p.add_argument("--prediction", type=Path, required=True); p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--path", default="fp4_pack_gemm")
    p.add_argument("--shift-from", nargs="+", help="default-setting prediction followed by its runs")
    args = parser.parse_args()
    {"calibrate": calibrate, "predict-clock": predict_clock, "heldout": heldout, "fit-formats": fit_formats,
     "predict-formats": predict_formats, "check": check}[args.mode](args)


if __name__ == "__main__":
    main()
