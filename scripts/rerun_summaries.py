"""Summaries for the FP4 block, clock pilot and full-pipeline clock runs, with the same scoring used on 2026-11-17
(previously inline). Each prints the table and verdict for one run directory.
  python -m scripts.rerun_summaries block DIR      (run-{1,2,3}.json from scripts.fp4_block)
  python -m scripts.rerun_summaries pilot DIR      (pilot.json from scripts.clock_pilot)
  python -m scripts.rerun_summaries pipeline DIR   (run/results.csv from scripts.clock_pipeline)
"""
import collections
import csv
import json
import statistics as st
import sys

DSVT_FP16_BACKBONE_MS = 36.82  # Phase B FP16* DSVT backbone median per forward


def block(d):
    runs = [json.load(open(f"{d}/run-{i}.json")) for i in (1, 2, 3)]
    variants = ("fp16_fused", "fp16_plain", "fp4_unfused", "fp4_fused", "fp4_fused_ln")
    med = lambda m, v: st.median(r2[v]["cuda_median_ms"] for r in runs for r2 in r["rows"] if r2["m"] == m)
    ms = [r["m"] for r in runs[0]["rows"]]
    calls = {r["m"]: r["calls"] for r in runs[0]["rows"]}
    fw = runs[0]["forwards_in_shape_record"]
    print("DSVT FFN block, median of 3 runs (ms); ratio = FP16* fused / variant (>1 means faster than FP16*)")
    for m in ms:
        print(f"  M={m:5d} " + "  ".join(f"{v} {med(m, v):.4f} ({med(m, 'fp16_fused') / med(m, v):.2f}x)" for v in variants))
    per = {v: sum(calls[m] * med(m, v) for m in ms) / fw for v in variants}
    print("Per backbone forward (calls / forwards):", "  ".join(f"{v} {per[v]:.3f} ms" for v in variants))
    print(f"FFN blocks per forward: {sum(calls.values()) / fw:.1f}; FP16* FFN time is "
          f"{100 * per['fp16_fused'] / DSVT_FP16_BACKBONE_MS:.1f}% of the {DSVT_FP16_BACKBONE_MS} ms FP16* DSVT backbone")
    err = {v: st.median(r2[v]["relative_error"] for r in runs for r2 in r["rows"]) for v in variants}
    print("Median relative error vs FP32 reference:", "  ".join(f"{v} {err[v]:.4f}" for v in variants))
    ok = all(med(m, "fp4_fused") <= med(m, "fp16_fused") for m in ms) and \
        all(med(m, "fp4_unfused") > max(med(m, "fp4_fused"), med(m, "fp16_fused")) for m in ms)
    print("B1 (fused FP4 >= FP16* fused at every M, unfused slower than both):", "CONFIRMED" if ok else "FALSIFIED")


def pilot(d):
    rows = json.load(open(f"{d}/pilot.json"))["rows"]
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["config"], r["variant"], r["clock_mhz"])].append(r)
    m = lambda c, v, f, k: st.mean(r[k] for r in agg[(c, v, f)])
    clocks = sorted({r["clock_mhz"] for r in rows})
    configs = list(dict.fromkeys(r["config"] for r in rows))
    print("Active energy above idle per forward (mJ) and time (ms), mean of 2 passes; * marks each variant's optimum")
    verdicts = []
    for c in configs:
        print(c)
        opt = {}
        for v in ("fp16", "fp4_unfused", "fp4_fused"):
            e = {f: m(c, v, f, "active_mj_per_forward") for f in clocks}
            opt[v] = min(e, key=e.get)
            print(f"  {v:12s} " + "  ".join(f"{f}:{e[f]:7.1f}{'*' if f == opt[v] else ' '}/{m(c, v, f, 'ms_per_forward'):.2f}ms"
                                         for f in clocks))
        for v in ("fp4_unfused", "fp4_fused"):
            a = m(c, v, opt["fp16"], "active_mj_per_forward") / m(c, v, opt[v], "active_mj_per_forward")
            b = m(c, "fp16", opt[v], "active_mj_per_forward") / m(c, "fp16", opt["fp16"], "active_mj_per_forward")
            verdicts.append((c, v, max(a, b)))
            print(f"  C1 {v}: optimum FP16* {opt['fp16']} MHz vs {v} {opt[v]} MHz; {v} at FP16*'s optimum costs "
                  f"{100 * (a - 1):.1f}% more; FP16* at {v}'s optimum costs {100 * (b - 1):.1f}% more")
        print("  idle W at clock: " + "  ".join(f"{f}:{m(c, 'fp16', f, 'idle_w'):.1f}" for f in clocks))
    for label, variant in (("C1 (>= 10% for the current unfused FP4):", "fp4_unfused"), ("Same test for fused FP4:", "fp4_fused")):
        print(label, ", ".join(f"{c} {'GO' if x >= 1.10 else 'no'} ({100 * (x - 1):.1f}%)" for c, v, x in verdicts if v == variant))


def pipeline(d):
    rows = list(csv.DictReader(open(f"{d}/run/results.csv")))
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["variant"], int(r["clock_mhz"]))].append(r)
    clocks = sorted({int(r["clock_mhz"]) for r in rows})
    f = lambda v, c, k: st.mean(float(r[k]) for r in g[(v, c)])
    energy = lambda v, c: f(v, c, "gpu_mj") + f(v, c, "cpu_mj")
    print("PointPillars/KITTI full pipeline, 12 sweep frames x 2 passes; per-frame means")
    print("GPU+CPU energy above idle (mJ) / wall median latency (ms); idle GPU W; * = energy optimum")
    best = {}
    for v in ("fp16", "fp16_matched", "fp4"):
        e = {c: energy(v, c) for c in clocks}
        best[v] = min(e, key=e.get)
        print(f"  {v:13s} " + "  ".join(f"{c}:{e[c]:6.1f}{'*' if c == best[v] else ' '}/{f(v, c, 'wall_median_ms'):5.2f}ms"
                                      for c in clocks))
        print(f"  {'':13s} saving at optimum vs 3090 MHz: {100 * (1 - e[best[v]] / e[3090]):.1f}%; latency "
              f"x{f(v, best[v], 'wall_median_ms') / f(v, 3090, 'wall_median_ms'):.2f}")
    print("  idle GPU W: " + "  ".join(f"{c}:{f('fp16', c, 'gpu_idle_w'):.1f}" for c in clocks))
    print("FP4 vs FP16* energy ratio at each clock: " +
          "  ".join(f"{c}:{energy('fp4', c) / energy('fp16_matched', c):.2f}" for c in clocks))
    print(f"FP4 at FP16*'s optimum ({best['fp16_matched']}) vs its own ({best['fp4']}): "
          f"{100 * (energy('fp4', best['fp16_matched']) / energy('fp4', best['fp4']) - 1):.1f}% more")


if __name__ == "__main__":
    {"block": block, "pilot": pilot, "pipeline": pipeline}[sys.argv[1]](sys.argv[2])
