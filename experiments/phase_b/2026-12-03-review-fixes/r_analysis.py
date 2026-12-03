"""Review fixes R1-R6 (STATUS 2026-12-03, pre-registered): CPU analyses of existing records. bmq:latest.
  python experiments/phase_b/2026-12-03-review-fixes/r_analysis.py
Writes r_results.json."""
import csv
import json
from pathlib import Path
import statistics
import numpy as np
from src.autotuner.env import SETTINGS, Quality, Traces, label, reward

HERE = Path(__file__).parent
B = Path("experiments/phase_b")
PART1 = {"pointpillars_kitti": B / "2026-11-01-pointpillars_kitti", "second_kitti": B / "2026-11-01-second_kitti",
         "pointpillars_nuscenes": B / "2026-11-02-pointpillars_nuscenes", "dsvt_kitti": B / "2026-11-03-dsvt_kitti"}
X3 = B / "2026-11-25-best-baselines"
VARIANTS = ("production_fp16", "fp16_best", "int8_best", "fp4_implicit")
STAGES = ("preprocess", "encode", "backbone", "head_nms")


def r1_r2():
    """Backbone speed change needed to change the dominant stage, against the matched FP16 of each precision."""
    out, residuals = {}, []
    for c, d in PART1.items():
        s = json.loads((d / "summary" / "summary.json").read_text())
        out[c] = {}
        for t, v in s["tiers"].items():
            residuals.append((c, t, v["nonadditivity_residual_ms"], v["full_mean_frame_median_ms"]))
            if t == "fp16":
                continue
            m = s["matched_fp16_baselines"].get(t, s["tiers"]["fp16"])  # BF16/FP8/INT8 on the TensorRT family use FP16
            ms = m["marginal_ms"]
            dom = max(STAGES, key=ms.get)
            other = max((x for x in STAGES if x != "backbone"), key=ms.get)
            achieved = ms["backbone"] / v["marginal_ms"]["backbone"]  # > 1 = faster
            if dom == "backbone":
                need = {"direction": "speedup", "factor": ms["backbone"] / ms[other], "runner_up": other}
            else:
                need = {"direction": "slowdown", "factor": ms[dom] / ms["backbone"], "dominant": dom}
            moved = max(STAGES, key=v["marginal_ms"].get) != dom
            out[c][t] = {"matched_dominant": dom, "need": need, "achieved_backbone_speedup": achieved,
                         "dominant_changed": moved, "dominant_now": max(STAGES, key=v["marginal_ms"].get)}
        for k, v in s["matched_fp16_baselines"].items():
            if isinstance(v, dict) and "nonadditivity_residual_ms" in v:
                residuals.append((c, f"matched_{k}", v["nonadditivity_residual_ms"], v["full_mean_frame_median_ms"]))
    rr = [{"config": c, "tier": t, "residual_ms": r, "pct": 100 * r / f} for c, t, r, f in residuals]
    return out, {"cells": rr, "max_abs_ms": max(abs(x["residual_ms"]) for x in rr),
                 "max_abs_pct": max(abs(x["pct"]) for x in rr)}


def r3():
    """p95 over frames of per-frame medians, X3 sessions pooled."""
    vals = {}
    for sess in sorted(X3.glob("x3-day*-s*")):
        for c in PART1:
            for row in csv.DictReader((sess / f"{c}.csv").open()):
                if row["measurement"] == "full" and row["variant"] in VARIANTS:
                    vals.setdefault((c, row["variant"]), []).append(float(row["wall_median_ms"]))
    out = {}
    for c in PART1:
        out[c] = {v: {"mean": statistics.mean(vals[(c, v)]), "p95": float(np.percentile(vals[(c, v)], 95)),
                      "p99": float(np.percentile(vals[(c, v)], 99)), "max": max(vals[(c, v)]), "n": len(vals[(c, v)])}
                  for v in VARIANTS}
        out[c]["packed_below_production_at_p95"] = out[c]["fp4_implicit"]["p95"] < out[c]["production_fp16"]["p95"]
        out[c]["order_at_p95"] = sorted(VARIANTS, key=lambda v: out[c][v]["p95"])
    return out


def r4():
    """Held-out oracle: choose per-frame settings on one FP16 trace, score them on the other."""
    inp = Path("experiments/phase_c/2026-11-21-f3-controller-inputs")
    q = Quality([inp / "calibration" / "fp16"])
    a = Traces([inp / "traces" / "fp16-controller_test"])
    b = Traces([Path("experiments/phase_c/2026-12-03-precision-invariance/n2_traces/pointpillars_kitti/fp16-controller_test")])
    frames = b.frames["fp16"]
    ok = [s for s in SETTINGS if q.eligible("fp16", s)]
    res = {}
    for name, (sel, score) in {"choose_original_score_repeat": (a, b), "choose_repeat_score_original": (b, a)}.items():
        static = min(ok, key=lambda s: statistics.mean(sel.latency("fp16", f, s) for f in frames))
        pick = {f: min(ok, key=lambda s: sel.latency("fp16", f, s)) for f in frames}
        base = statistics.mean(score.latency("fp16", f, static) for f in frames)
        oracle = statistics.mean(score.latency("fp16", f, pick[f]) for f in frames)
        insample = statistics.mean(min(score.latency("fp16", f, s) for s in ok) for f in frames)
        res[name] = {"static": label(static), "heldout_headroom_pct": 100 * (base - oracle) / base,
                     "insample_headroom_pct": 100 * (base - insample) / base}
    return res


def r5():
    """Deadline misses at tightened budgets on the original-code PP KITTI controller test traces (T3's traces)."""
    tr = Path("experiments/phase_c/2026-11-16-controller-traces")
    out = {}
    for t in ("fp16", "bf16", "fp8", "int8", "fp4"):
        rows = list(csv.DictReader((tr / f"{t}-controller_test" / "results.csv").open()))
        med = {(r["frame_id"], r["setting"]): float(r["latency_median_ms"]) for r in rows if r["measurement"] == "full"}
        p95 = {(r["frame_id"], r["setting"]): float(r["latency_p95_ms"]) for r in rows if r["measurement"] == "full"}
        frames = sorted({f for f, _ in med})
        budgets = (12.0, 13.0, 15.0) if t == "fp4" else (7.0, 8.0, 10.0)
        pol = {"fixed": lambda f: "cpu@0.5", "default": lambda f: "gpu@0.1",
               "latency_oracle": lambda f: min(("cpu@0.3", "cpu@0.5", "cpu@0.7", "gpu@0.3", "gpu@0.5", "gpu@0.7"),
                                               key=lambda s: med[(f, s)])}
        out[t] = {}
        for name, fn in pol.items():
            out[t][name] = {f"{b:g}ms": {"miss_pct_median": 100 * statistics.mean(med[(f, fn(f))] > b for f in frames),
                                         "miss_pct_p95": 100 * statistics.mean(p95[(f, fn(f))] > b for f in frames)}
                            for b in budgets}
            out[t][name]["p95_over_frames_ms"] = float(np.percentile([med[(f, fn(f))] for f in frames], 95))
            out[t][name]["max_ms"] = max(p95[(f, fn(f))] for f in frames)
    return out


def r6():
    """Launches and GPU kernel time per frame (X7 torch-profiler records) vs X3 frame latency."""
    k = json.loads((X3 / "x7" / "kernels.json").read_text())
    x = json.loads((X3 / "score_x.json").read_text())["X3"]
    out = {}
    for c in PART1:
        out[c] = {}
        for v in VARIANTS:
            if v not in k[c]:
                continue
            launches = sum(r["launches_per_frame"] for r in k[c][v]["kernels"])
            gpu = k[c][v]["gpu_ms_per_frame"]
            frame = x[c]["frame"]["ms"][v]
            out[c][v] = {"launches_per_frame": launches, "gpu_kernel_ms": gpu, "frame_ms": frame,
                         "frame_minus_gpu_ms": frame - gpu}
    return out


def main():
    r1, r2 = r1_r2()
    res = {"R1": r1, "R2": r2, "R3": r3(), "R4": r4(), "R5": r5(), "R6": r6()}
    (HERE / "r_results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1)[:200])


if __name__ == "__main__":
    main()
