"""R2-R4 scorecard: per target/tier, seed-mean held-out mAP and latency of each policy, against (a) the best of the six
statics and (b) the best accuracy-admissible static (static whose held-out mAP is < 1.0 below the condition's
reference setting). Usage: python experiments/phase_c/2026-11-21-f3-transfer/scorecard.py CONDITION_DIR..."""
import csv, statistics as st, sys
from pathlib import Path
POLICIES = ("fixed", "rule", "table_q", "kernel_q")
for d in map(Path, sys.argv[1:]):
    acc = list(csv.DictReader(open(d / "accuracy.csv"))); lat = list(csv.DictReader(open(d / "results.csv")))
    print(f"{d.name}: {sum(r['accuracy_violation'] == 'True' for r in acc if not r['policy'].startswith('static_'))} accuracy "
          f"violations, {sum(int(r['lookup_violations']) for r in lat if r['seed'])} lookup, "
          f"{sum(int(r['deadline_misses']) for r in lat if r['seed'])} deadline")
    for key in sorted({(r["config"], r["tier"]) for r in acc}):
        a = [r for r in acc if (r["config"], r["tier"]) == key]; l = [r for r in lat if (r["config"], r["tier"]) == key]
        m = lambda p: st.mean(float(r["map"]) for r in a if r["policy"] == p)
        ms = lambda p: st.mean(float(r["mean_latency_ms"]) for r in l if r["policy"] == p)
        statics = [r["policy"] for r in a if r["policy"].startswith("static_") and r["policy"] != "static_gpu@0.1"]
        best = min(statics, key=ms)
        admissible = [s for s in statics if float(next(r for r in a if r["policy"] == s)["drop_vs_reference"]) < 1.0]
        best_ok = min(admissible, key=ms)
        print(f"  {key[0]:22s} {key[1]:4s} ref {a[0]['reference_setting']}  static cpu@0.5 mAP {m('static_cpu@0.5'):.2f} | "
              f"best static {best[7:]} {ms(best):.2f} ms | best admissible {best_ok[7:]} {ms(best_ok):.2f} ms "
              f"mAP {m(best_ok):.2f}")
        for p in POLICIES:
            print(f"      {p:9s} mAP {m(p):6.2f}  {ms(p):7.2f} ms  {100 * (ms(p) / ms(best) - 1):+6.2f}% vs best "
                  f"{100 * (ms(p) / ms(best_ok) - 1):+6.2f}% vs best admissible")
