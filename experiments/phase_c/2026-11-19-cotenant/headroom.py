"""C2a/C2b: per-frame hindsight headroom on the same PP KITTI controller_test frames, idle vs GPU co-tenant.
headroom = (mean latency of the best static eligible setting - mean per-frame best eligible setting) / best static."""
import csv, statistics
from pathlib import Path
from src.autotuner.env import SETTINGS, TIERS, Quality, Traces, label

quality = Quality([Path("experiments/phase_c/2026-11-15-calibration") / t for t in TIERS])
contended = Traces(sorted(Path("experiments/phase_c/2026-11-19-cotenant-traces/pointpillars_kitti").glob("*-controller_test")))
idle = Traces([Path("experiments/phase_c/2026-11-16-controller-traces") / f"{t}-controller_test" for t in ("fp16", "fp4")])
print("tier  condition   best static (ms)   per-frame oracle   headroom   static latency by setting")
for tier in ("fp16", "fp4"):
    frames = contended.frames[tier]
    for name, traces in (("idle", idle), ("co-tenant", contended)):
        ok = [s for s in SETTINGS if quality.eligible(tier, s)]
        means = {s: statistics.mean(traces.latency(tier, f, s) for f in frames) for s in ok}
        best = min(means, key=means.get)
        floor = statistics.mean(min(traces.latency(tier, f, s) for s in ok) for f in frames)
        print(f"{tier:5s} {name:10s} {label(best):8s} {means[best]:7.3f}   {floor:7.3f}   "
              f"{100 * (means[best] - floor) / means[best]:5.2f}%   " + " ".join(f"{label(s)}={v:.2f}" for s, v in means.items()))
rows = list(csv.DictReader(open("experiments/phase_c/2026-11-19-cotenant/transfer/results.csv")))
pol = [r for r in rows if r["policy"] in ("fixed", "rule", "table_q", "kernel_q")]
print("C2b: lookup violations", sum(int(r["lookup_violations"]) for r in pol),
      "| deadline misses", sum(int(r["deadline_misses"]) for r in pol), f"| {len(pol)} policy runs")
