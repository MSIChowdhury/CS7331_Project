"""Phase C calibration summary: per-setting full-frame latency, accuracy, and paired change vs the floor (cpu@0.5)."""
import csv, json, random, statistics as s, collections as c, sys
D = sys.argv[1]
rng = random.Random(7331)
def ci(xs):
    b = sorted(s.mean(rng.choices(xs, k=len(xs))) for _ in range(2000))
    return b[50], b[1949]
out = {}
for t in "fp16 bf16 fp8 int8 fp4".split():
    run = json.load(open(f"{D}/{t}/run.json"))
    full = c.defaultdict(dict)
    for r in csv.DictReader(open(f"{D}/{t}/results.csv")):
        if r["measurement"] == "full":
            full[r["setting"]][r["frame_id"]] = float(r["latency_median_ms"])
    frames = sorted(full["cpu@0.5"])
    rows = {}
    for k, v in full.items():
        rel = [100 * (full["cpu@0.5"][f] - v[f]) / full["cpu@0.5"][f] for f in frames]  # % faster than floor
        rows[k] = {"full_median_ms": round(s.median(v.values()), 3), "pct_faster_than_floor": round(s.mean(rel), 2),
                   "ci95": [round(x, 2) for x in ci(rel)], "map": round(run["accuracy"][k]["map_moderate"], 2)}
    out[t] = {"switch_cost_us": round(run["switch_cost_ms"] * 1000, 2), "settings": rows}
    print(t, f"switch {out[t]['switch_cost_us']}us")
    for k, r in rows.items():
        print(f"  {k:8s} {r['full_median_ms']:7.3f} ms  {r['pct_faster_than_floor']:+6.2f}% {r['ci95']}  mAP {r['map']}")
json.dump(out, open(f"{D}/summary.json", "w"), indent=2)
