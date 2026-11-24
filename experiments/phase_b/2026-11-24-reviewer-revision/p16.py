"""P16 (registered 2026-11-24, STATUS): does the unfused-FP4 crossover move as the model predicts when the packer reads
2-byte (FP16) instead of FP32 activations? Reviewer question: the 436-859 crossover charged the packer 4.5625 bytes per
element because the original path packs FP32 activations.

  predict   no new fit: the 2026-11-16 parameters (prediction.json) for FP16 GEMM, FP4 GEMM and the packer's c and B,
            with packer bytes 2.5625 MK (FP16 read, E2M1 + E4M3 write). Writes p16_prediction.json.
  sweep     bmq:sparse-int8, GPU: per held-out shape and observed LiDAR shape, CUDA median of torch.mm (FP16), pack16
            (FP16 in) and pack16 + pinned FP4 GEMM; 10 warmups, 100 repeats, core 2.
  check     the 2026-11-16 criteria: sign right on decided points (|S_pred - 1| >= 0.15), median ratio error <= 1.25,
            measured crossover within 1.5x of predicted for every (M, K).
  python experiments/phase_b/2026-11-24-reviewer-revision/p16.py {predict|sweep --output F|check --runs F1 F2 F3}"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import numpy as np
from scripts import fp4_breakeven_model as bm

HERE = Path(__file__).parent
BASE = Path("experiments/phase_b/2026-11-16-fp4-breakeven")


def t(params, kernel, m, n, k):
    c, bandwidth, peak = np.exp(params[kernel if kernel != "pack16" else "fp4_pack"])
    if kernel == "pack16":
        return c + 2.5625 * m * k / bandwidth
    return bm.model(params[kernel], kernel, m, n, k)


def speedup(params, m, n, k):
    return t(params, "fp16_mm", m, n, k) / (t(params, "pack16", m, n, k) + t(params, "fp4_gemm", m, n, k))


def predict(_):
    base = json.loads((BASE / "prediction.json").read_text())
    params = base["parameters_log"]
    held = [tuple(x) for x in base["held_out"]]
    dense = range(64, 8193, 64)
    record = {"kind": "p16_prediction", "parameters_log": params, "packer_bytes_per_element": 2.5625,
              "criteria": bm.CRITERIA, "held_out": held,
              "predicted_speedup": {f"{m},{n},{k}": speedup(params, m, n, k) for m, n, k in held},
              "predicted_breakeven_n": {f"{m},{k}": bm.breakeven_n([(n, speedup(params, m, n, k)) for n in dense])
                                        for k in bm.HELD_OUT_K for m in bm.HELD_OUT_M},
              "fp32_packer_predicted_breakeven_n": base["predicted_breakeven_n"]}
    out = HERE / "p16_prediction.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("predicted_breakeven_n", "fp32_packer_predicted_breakeven_n")}, indent=1))


def sweep(args):
    import torch
    from scripts.run_phase0 import measure
    from src.pipeline.fast_lowering import load_cached_fp4
    spec = importlib.util.spec_from_file_location("ka", HERE / "kernel_ablation.py")
    ka = importlib.util.module_from_spec(spec); spec.loader.exec_module(ka)
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    packed, p16 = load_cached_fp4(), ka.pack16_ext()
    held = {tuple(x) for x in json.loads((HERE / "p16_prediction.json").read_text())["held_out"]}
    observed = set()
    for path in sorted(BASE.glob("shapes-*.json")):
        for frame in json.loads(path.read_text())["frames"]:
            observed.update(tuple(c) for c in frame["calls"])
    deadline = __import__("time").monotonic() + 3.9 * 3600
    med = lambda fn: statistics.median(measure(fn, 10, 100, deadline)[1])
    gen = torch.Generator(device="cuda").manual_seed(7331)
    rows = []
    with torch.inference_mode():
        for m, n, k in sorted(held | observed):
            a16 = torch.randn(m, k, device="cuda", generator=gen).half()
            w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
            ag, wg = float(a16.abs().max()) / 2688, float(w.abs().max()) / 2688
            pw, sw, _ = packed.pack(w, m, n, False, wg, False)
            w16 = w.t().contiguous().half()
            row = {"m": m, "n": n, "k": k, "held_out": (m, n, k) in held, "observed": (m, n, k) in observed,
                   "fp16_mm": med(lambda: torch.mm(a16, w16)),
                   "pack16": med(lambda: p16.pack16(a16, m, n, ag)),
                   "pack16_gemm": med(lambda: packed.gemm(*p16.pack16(a16, m, n, ag), pw, sw, m, n, k, ag * wg))}
            row["speedup"] = row["fp16_mm"] / row["pack16_gemm"]
            rows.append(row)
            print(json.dumps(row), flush=True)
            del a16, w, pw, sw, w16
    args.output.write_text(json.dumps({"rows": rows}, indent=2) + "\n")


def check(args):
    pred = json.loads((HERE / "p16_prediction.json").read_text())
    measured = {}
    for run in args.runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            if r["held_out"]:
                measured.setdefault(f"{r['m']},{r['n']},{r['k']}", []).append(r["speedup"])
    c = pred["criteria"]
    signs, ratios, lines = [], [], []
    for key, p in pred["predicted_speedup"].items():
        s = statistics.median(measured[key])
        ratios.append(abs(math.log(s / p)))
        decided = abs(p - 1) >= c["sign_margin"]
        if decided:
            signs.append((p > 1) == (s > 1))
        lines.append(f"  M,N,K={key:16s} predicted {p:.2f}x measured {s:.2f}x" + ("" if decided else " (near tie)"))
    be = {}
    for mk, p in pred["predicted_breakeven_n"].items():
        m, k = mk.split(",")
        curve = [(int(key.split(",")[1]), statistics.median(v)) for key, v in measured.items()
                 if key.split(",")[0] == m and key.split(",")[2] == k]
        be[mk] = (p, bm.breakeven_n(curve))
    c1, c2 = all(signs), math.exp(statistics.median(ratios)) <= c["median_ratio_error"]
    c3 = all(p and b and max(p, b) / min(p, b) <= c["breakeven_factor"] for p, b in be.values())
    text = "\n".join(["P16 held-out check (median over runs)"] + lines + [
        f"(1) sign right on {sum(signs)}/{len(signs)} decided points: {'pass' if c1 else 'FAIL'}",
        f"(2) median ratio error {math.exp(statistics.median(ratios)):.3f}: {'pass' if c2 else 'FAIL'}",
        "(3) crossover N predicted vs measured: " + "; ".join(f"M,K={mk} {p and round(p)} vs {b and round(b)}"
                                                          for mk, (p, b) in be.items()) + f": {'pass' if c3 else 'FAIL'}",
        f"CONFIRMED: {c1 and c2 and c3}"])
    print(text)
    (HERE / "p16_check.txt").write_text(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("predict")
    s = sub.add_parser("sweep"); s.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("check"); c.add_argument("--runs", nargs="+", required=True)
    args = p.parse_args()
    {"predict": predict, "sweep": sweep, "check": check}[args.mode](args)
