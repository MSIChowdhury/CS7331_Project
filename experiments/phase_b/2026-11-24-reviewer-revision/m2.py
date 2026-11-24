"""M2 (registered 2026-11-24, STATUS): does a model with one per-output epilogue term predict the fused FP4 GEMM, where
the 2026-11-16 model failed (median error 1.83x)? Reviewer request: a model that covers the optimized regime.

  fit+predict  t_fused = c + max(bytes / B, flops / P) + e*M*N, bytes = 0.5625(MK + NK) + 0.5625 MN (packed in and out),
               four parameters fitted in log time on the 2026-11-19 clean fused sweep (118 shapes, median of 3 runs).
               FP16 GEMM keeps its 2026-11-16 fit. Predict S = t_fp16 / t_fused on 30 held-out shapes whose (N, K)
               pairs were never measured: N in {96, 160, 320, 640, 1280}, K in {96, 320, 768}, M in {8192, 65536}.
  sweep        bmq:sparse-int8, GPU: torch.mm FP16 and the fused FP4 GEMM on the held-out shapes (10 warmups, 100 reps).
  check        sign of S - 1 right on decided points (|S_pred - 1| >= 0.15); median ratio error <= 1.25.
  python experiments/phase_b/2026-11-24-reviewer-revision/m2.py {predict|sweep --output F|check --runs F1 F2 F3}"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import numpy as np
from scipy.optimize import least_squares
from scripts import fp4_breakeven_model as bm

HERE = Path(__file__).parent
FUSED = [Path(f"experiments/phase_b/2026-11-19-clean-rerun/fp4-extensions/run-{i}.json") for i in (1, 2, 3)]
HELD = [(m, n, k) for n in (96, 160, 320, 640, 1280) for k in (96, 320, 768) for m in (8192, 65536)]
CRITERIA = {"sign_margin": 0.15, "median_ratio_error": 1.25}


def t_fused(p, m, n, k):
    c, bandwidth, peak, e = np.exp(p)
    return c + max((0.5625 * (m * k + n * k) + 0.5625 * m * n) / bandwidth, 2 * m * n * k / peak) + e * m * n


def predict(_):
    runs = [json.loads(f.read_text())["rows"] for f in FUSED]
    pts = {}
    for rows in runs:
        for r in rows:
            pts.setdefault((r["m"], r["n"], r["k"]), []).append(r["fp4_fused"]["cuda_median_ms"])
    data = [(m, n, k, statistics.median(v)) for (m, n, k), v in pts.items()]
    seen = {(n, k) for _, n, k, _ in data}
    assert not seen & {(n, k) for _, n, k in HELD}, "held-out (N, K) pairs must be unseen"
    res = least_squares(lambda p: [math.log(t_fused(p, m, n, k) / t) for m, n, k, t in data], np.log([0.005, 5e8, 3e11, 1e-7]))
    fit_err = float(np.exp(np.median(np.abs(res.fun))))
    fp16 = json.loads(Path("experiments/phase_b/2026-11-16-fp4-breakeven/prediction.json").read_text())["parameters_log"]["fp16_mm"]
    s = lambda m, n, k: bm.model(fp16, "fp16_mm", m, n, k) / t_fused(res.x, m, n, k)
    c, b, p, e = np.exp(res.x)
    record = {"kind": "m2_prediction", "fitted_on": [str(f) for f in FUSED], "shapes_fitted": len(data),
              "parameters_log": res.x.tolist(),
              "parameters": {"c_us": c * 1e3, "B_GBs": b * 1e3 / 1e9, "P_TFLOPs": p * 1e3 / 1e12, "e_ns_per_output": e * 1e6},
              "fit_median_time_ratio_error": fit_err, "criteria": CRITERIA, "held_out": HELD,
              "predicted_speedup": {f"{m},{n},{k}": s(m, n, k) for m, n, k in HELD}}
    out = HERE / "m2_prediction.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("parameters", "fit_median_time_ratio_error")}, indent=1))


def sweep(args):
    import torch
    from scripts.fp4_breakeven import E2M1_MAX, E4M3_MAX
    from scripts.fp4_extensions import load_fused
    from scripts.run_phase0 import measure
    from src.pipeline.fast_lowering import load_cached_fp4
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    packed, fused = load_cached_fp4(), load_fused()
    deadline = __import__("time").monotonic() + 3.9 * 3600
    med = lambda fn: statistics.median(measure(fn, 10, 100, deadline)[1])
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    rows = []
    with torch.inference_mode():
        for m, n, k in HELD:
            a = torch.randn(m, k, device="cuda", generator=gen)
            w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
            ga, gw = (float(x.abs().max()) / (E2M1_MAX * E4M3_MAX) for x in (a, w))
            pa, sa, ra = packed.pack(a, m, n, True, ga, True)
            pw, sw, rw = packed.pack(w, m, n, False, gw, True)
            a16, w16 = a.half(), w.t().contiguous().half()
            norm = torch.tensor([E2M1_MAX * E4M3_MAX / float(ra.abs().max() * rw.abs().max() * k ** .5)], device="cuda")
            row = {"m": m, "n": n, "k": k, "fp16_mm": med(lambda: torch.mm(a16, w16)),
                   "fp4_fused": med(lambda: fused.fused_gemm(pa, sa, pw, sw, norm, m, n, k, ga * gw))}
            row["speedup"] = row["fp16_mm"] / row["fp4_fused"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps({"rows": rows}, indent=2) + "\n")


def check(args):
    pred = json.loads((HERE / "m2_prediction.json").read_text())
    measured = {}
    for run in args.runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            measured.setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(r["speedup"])
    signs, ratios, lines = [], [], []
    for key, p in pred["predicted_speedup"].items():
        s = statistics.median(measured[key])
        ratios.append(abs(math.log(s / p)))
        decided = abs(p - 1) >= CRITERIA["sign_margin"]
        if decided:
            signs.append((p > 1) == (s > 1))
        lines.append(f"  M,N,K={key:16s} predicted {p:.2f}x measured {s:.2f}x" + ("" if decided else " (near tie)"))
    c1, c2 = all(signs), math.exp(statistics.median(ratios)) <= CRITERIA["median_ratio_error"]
    text = "\n".join(["M2 held-out check (median over runs)"] + lines + [
        f"(1) sign right on {sum(signs)}/{len(signs)} decided points: {'pass' if c1 else 'FAIL'}",
        f"(2) median ratio error {math.exp(statistics.median(ratios)):.3f}: {'pass' if c2 else 'FAIL'}",
        f"CONFIRMED: {c1 and c2}"])
    print(text)
    (HERE / "m2_check.txt").write_text(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("predict")
    s = sub.add_parser("sweep"); s.add_argument("--output", type=Path, required=True); s.add_argument("--seed", type=int, default=7331)
    c = sub.add_parser("check"); c.add_argument("--runs", nargs="+", required=True)
    args = p.parse_args()
    {"predict": predict, "sweep": sweep, "check": check}[args.mode](args)
