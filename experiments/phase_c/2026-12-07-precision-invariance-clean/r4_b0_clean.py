"""R4 (STATUS 2026-12-03) on the clean N2 repeat traces (STATUS 2026-12-07): r_analysis.r4 with only the trace folder changed.
Also B0's FP16 budget latencies on the clean point-budget test traces. CPU.  Writes r4_b0_clean.json."""
import csv, json, statistics
from pathlib import Path
import importlib.util
s_ = importlib.util.spec_from_file_location("r_analysis", "experiments/phase_b/2026-12-03-review-fixes/r_analysis.py")
ra = importlib.util.module_from_spec(s_); s_.loader.exec_module(ra)
Quality, Traces, SETTINGS, label = ra.Quality, ra.Traces, ra.SETTINGS, ra.label
HERE = Path(__file__).parent


def r4():
    """Held-out oracle: choose per-frame settings on one FP16 trace, score them on the other."""
    inp = Path("experiments/phase_c/2026-11-21-f3-controller-inputs")
    q = Quality([inp / "calibration" / "fp16"])
    a = Traces([inp / "traces" / "fp16-controller_test"])
    b = Traces([Path("experiments/phase_c/2026-12-07-precision-invariance-clean/n2_traces/pointpillars_kitti/fp16-controller_test")])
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


def b0():
    out = {}
    for d in ("experiments/phase_c/2026-12-03-point-budget", "experiments/phase_c/2026-12-07-point-budget-clean"):
        rows = list(csv.DictReader(open(f"{d}/traces/fp16-controller_test/results.csv")))
        out[d] = {b: statistics.mean(float(r["latency_median_ms"]) for r in rows if r["budget"] == b) for b in ("1.0", "0.75", "0.5", "0.25")}
    return out


if __name__ == "__main__":
    res = {"R4": r4(), "B0_fp16_test_latency_ms": b0()}
    (HERE / "r4_b0_clean.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
