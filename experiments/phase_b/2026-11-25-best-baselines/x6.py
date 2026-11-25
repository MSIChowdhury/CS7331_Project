"""X6 (registered 2026-11-25, STATUS): one repair attempt of the width model (Equation 1), then a test on new shapes.
Diagnosis of the failed P16 test: the FP16-input packer took 1.27-1.35x its predicted time, i.e. packing time does not
fall in proportion to the bytes read. Repair (one added parameter): packer time = c + MK (b / B + tau), with b the
packer's bytes per element (4.5625 for FP32 input, 2.5625 for FP16 input) and tau a per-element cost; one (c, B, tau)
for both packers. GEMM models unchanged in form. Every parameter is refitted in log time on all data measured so far
(2026-11-16 sweep and confirmation runs, P16 runs); the test points are new: N in HELD_N, K in {512, 2048} (no
measured (N, K) pair), M in {16384, 65536}, timed for both the FP32-input and the FP16-input packer path.
Criteria (as 2026-11-16 / P16): sign right on decided points (|S_pred - 1| >= 0.15), median ratio error <= 1.25,
measured crossover N within 1.5x of predicted for every (M, K); must hold for both paths.
  predict                         fit and write x6_prediction.json (refuses to overwrite)
  sweep --output F                bmq:sparse-int8, GPU: time the test points (10 warmups, 100 repeats, core 2)
  check --runs F1 F2 F3           score; writes x6_check.txt"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import numpy as np
from scipy.optimize import least_squares
from scripts import fp4_breakeven_model as bm

HERE = Path(__file__).parent
BASE = Path("experiments/phase_b/2026-11-16-fp4-breakeven")
REV = Path("experiments/phase_b/2026-11-24-reviewer-revision")
HELD_N = (224, 448, 576, 704, 832, 1088, 1408, 1792, 2560)
HELD_K = (512, 2048)
HELD_M = (16384, 65536)
PACK_BYTES = {"fp32": 4.5625, "fp16": 2.5625}


def pack_time(p, m, k, b):
    c, bandwidth, tau = np.exp(p)
    return c + m * k * (b / bandwidth + tau)


def data():
    gemm = {"fp16_mm": [], "fp4_gemm": []}
    pack = []
    for path in [BASE / "sweep.json"] + [BASE / f"confirm-{i}.json" for i in (1, 2, 3)]:
        for r in json.loads(path.read_text())["rows"]:
            for kern in gemm:
                gemm[kern].append((r["m"], r["n"], r["k"], r[kern]["cuda_median_ms"]))
            pack.append((r["m"], r["k"], PACK_BYTES["fp32"], r["fp4_pack"]["cuda_median_ms"]))
    for i in (1, 2, 3):
        for r in json.loads((REV / f"p16-run{i}.json").read_text())["rows"]:
            gemm["fp16_mm"].append((r["m"], r["n"], r["k"], r["fp16_mm"]))
            pack.append((r["m"], r["k"], PACK_BYTES["fp16"], r["pack16"]))
    return gemm, pack


def fit_gemm(times, kernel):
    res = least_squares(lambda p: [math.log(bm.model(p, kernel, m, n, k) / t) for m, n, k, t in times],
                        np.log([0.005, 5e8, 1e11]))
    return res.x.tolist(), float(np.exp(np.median(np.abs(res.fun))))


def fit_pack(rows):
    res = least_squares(lambda p: [math.log(pack_time(p, m, k, b) / t) for m, k, b, t in rows],
                        np.log([0.01, 6e8, 1e-9]))
    return res.x.tolist(), float(np.exp(np.median(np.abs(res.fun))))


def speedup(params, m, n, k, path):
    return bm.model(params["fp16_mm"], "fp16_mm", m, n, k) / (
        pack_time(params["pack"], m, k, PACK_BYTES[path]) + bm.model(params["fp4_gemm"], "fp4_gemm", m, n, k))


def held_out():
    return [(m, n, k) for n in HELD_N for k in HELD_K for m in HELD_M]


def predict(_):
    out = HERE / "x6_prediction.json"
    if out.exists():
        raise FileExistsError(out)
    gemm, pack = data()
    seen = {(n, k) for rows in gemm.values() for _, n, k, _ in rows}
    assert not seen & {(n, k) for _, n, k in held_out()}, "test (N, K) pairs must be unmeasured"
    params, err = {}, {}
    for kern, rows in gemm.items():
        params[kern], err[kern] = fit_gemm(rows, kern)
    params["pack"], err["pack"] = fit_pack(pack)
    dense = range(64, 8193, 64)
    record = {"kind": "x6_prediction", "parameters_log": params, "fit_median_time_ratio_error": err,
              "fit_points": {k: len(v) for k, v in gemm.items()} | {"pack": len(pack)},
              "criteria": bm.CRITERIA, "held_out": held_out(),
              "predicted_speedup": {p: {f"{m},{n},{k}": speedup(params, m, n, k, p) for m, n, k in held_out()}
                                    for p in PACK_BYTES},
              "predicted_breakeven_n": {p: {f"{m},{k}": bm.breakeven_n([(n, speedup(params, m, n, k, p)) for n in dense])
                                            for k in HELD_K for m in HELD_M} for p in PACK_BYTES}}
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("fit_median_time_ratio_error", "predicted_breakeven_n")}, indent=1))


def sweep(args):
    import torch
    from scripts.run_phase0 import measure
    from src.pipeline.fast_lowering import load_cached_fp4
    spec = importlib.util.spec_from_file_location("ka", REV / "kernel_ablation.py")
    ka = importlib.util.module_from_spec(spec); spec.loader.exec_module(ka)
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    ext, p16 = load_cached_fp4(), ka.pack16_ext()
    deadline = __import__("time").monotonic() + 3.9 * 3600
    med = lambda fn: statistics.median(measure(fn, 10, 100, deadline)[1])
    gen = torch.Generator(device="cuda").manual_seed(7331)
    rows = []
    with torch.inference_mode():
        for m, n, k in held_out():
            a = torch.randn(m, k, device="cuda", generator=gen)
            a16 = a.half()
            w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
            ag, wg = float(a.abs().max()) / 2688, float(w.abs().max()) / 2688
            pw, sw, _ = ext.pack(w, m, n, False, wg, False)
            w16 = w.t().contiguous().half()
            row = {"m": m, "n": n, "k": k, "fp16_mm": med(lambda: torch.mm(a16, w16)),
                   "pack32": med(lambda: ext.pack(a, m, n, True, ag, False)),
                   "pack16": med(lambda: p16.pack16(a16, m, n, ag)),
                   "pack32_gemm": med(lambda: ext.gemm(*ext.pack(a, m, n, True, ag, False)[:2], pw, sw, m, n, k, ag * wg)),
                   "pack16_gemm": med(lambda: ext.gemm(*p16.pack16(a16, m, n, ag), pw, sw, m, n, k, ag * wg))}
            row["speedup"] = {"fp32": row["fp16_mm"] / row["pack32_gemm"], "fp16": row["fp16_mm"] / row["pack16_gemm"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del a, a16, w, pw, sw, w16
    args.output.write_text(json.dumps({"rows": rows}, indent=2) + "\n")


def check(args):
    pred = json.loads((HERE / "x6_prediction.json").read_text())
    c = pred["criteria"]
    measured = {}
    for run in args.runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            for p in PACK_BYTES:
                measured.setdefault(p, {}).setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(r["speedup"][p])
    lines, ok = ["X6 test on new shapes (median over runs)"], True
    for p in PACK_BYTES:
        signs, ratios = [], []
        for key, s_pred in pred["predicted_speedup"][p].items():
            s = statistics.median(measured[p][key])
            ratios.append(abs(math.log(s / s_pred)))
            if abs(s_pred - 1) >= c["sign_margin"]:
                signs.append((s_pred > 1) == (s > 1))
            lines.append(f"  {p} M,N,K={key:16s} predicted {s_pred:.2f}x measured {s:.2f}x")
        be = {}
        for mk, b_pred in pred["predicted_breakeven_n"][p].items():
            m, k = mk.split(",")
            curve = [(int(key.split(",")[1]), statistics.median(v)) for key, v in measured[p].items()
                     if key.split(",")[0] == m and key.split(",")[2] == k]
            be[mk] = (b_pred, bm.breakeven_n(curve))
        c1, c2 = all(signs), math.exp(statistics.median(ratios)) <= c["median_ratio_error"]
        c3 = all(a and b and max(a, b) / min(a, b) <= c["breakeven_factor"] for a, b in be.values())
        ok &= c1 and c2 and c3
        lines += [f"{p} packer: (1) sign right on {sum(signs)}/{len(signs)} decided: {'pass' if c1 else 'FAIL'}; "
                  f"(2) median ratio error {math.exp(statistics.median(ratios)):.3f}: {'pass' if c2 else 'FAIL'}; "
                  "(3) crossover N predicted vs measured " + "; ".join(f"M,K={mk} {a and round(a)} vs {b and round(b)}"
                                                                     for mk, (a, b) in be.items())
                  + f": {'pass' if c3 else 'FAIL'}"]
    lines.append(f"CONFIRMED: {ok}")
    text = "\n".join(lines)
    print(text)
    (HERE / "x6_check.txt").write_text(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("predict")
    s = sub.add_parser("sweep"); s.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("check"); c.add_argument("--runs", nargs="+", required=True)
    args = p.parse_args()
    {"predict": predict, "sweep": sweep, "check": check}[args.mode](args)
