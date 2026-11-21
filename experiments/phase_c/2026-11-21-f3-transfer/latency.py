"""Latency side of R2-R5: seed-mean policy latency vs the best of the six statics (overhead included, as T2),
per-frame hindsight headroom (best static - per-frame oracle) / best static, lookup/deadline violation counts.
  python experiments/phase_c/2026-11-21-f3-transfer/latency.py RESULTS.csv..."""
import csv, statistics as st, sys
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    print(path)
    pol = [r for r in rows if r["seed"] != ""]
    print(f"  lookup violations {sum(int(r['lookup_violations']) for r in pol)}, deadline misses "
          f"{sum(int(r['deadline_misses']) for r in pol)} in {len(pol)} policy runs")
    for key in sorted({(r["config"], r["tier"]) for r in rows}):
        g = [r for r in rows if (r["config"], r["tier"]) == key]
        mean = lambda p: st.mean(float(r["mean_latency_ms"]) for r in g if r["policy"] == p)
        statics = {r["policy"][7:]: float(r["mean_latency_ms"]) for r in g if r["policy"].startswith("static_")}
        best = min(statics, key=statics.get); b = statics[best]
        oracle = mean("per_frame_oracle")
        pct = {p: 100 * (mean(p) - b) / b for p in ("fixed", "rule", "table_q", "kernel_q") if any(r["policy"] == p for r in g)}
        print(f"  {key[0]:22s} {key[1]:4s} ref {g[0].get('reference_setting') or 'cpu@0.5':8s} best static {best} {b:.2f} ms | headroom "
              f"{100 * (b - oracle) / b:.2f}% | " + " ".join(f"{p} {v:+.2f}%" for p, v in pct.items())
              + " | statics " + " ".join(f"{s}={v:.2f}" for s, v in sorted(statics.items())))
