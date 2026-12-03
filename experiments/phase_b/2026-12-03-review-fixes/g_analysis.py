"""G1-G3 (STATUS 2026-12-03 review fixes, pre-registered). CPU, bmq:latest.
  python experiments/phase_b/2026-12-03-review-fixes/g_analysis.py
Writes g_results.json."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
X3 = json.loads(Path("experiments/phase_b/2026-11-25-best-baselines/score_x.json").read_text())["X3"]
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
VARIANTS = ("production_fp16", "fp16_best", "int8_best", "fp4_implicit")


def frame_ms(run):
    s = json.loads((HERE / run / "summary.json").read_text())
    return {c: s[c]["frame_ms"] for c in CONFIGS}


def order(ms):
    return sorted(VARIANTS, key=ms.get)


def g1():
    cold = frame_ms("g1-cold")
    out = {}
    for c in CONFIGS:
        hot = X3[c]["frame"]["ms"]
        out[c] = {"cold_ms": cold[c], "cold_minus_hot_ms": {v: cold[c][v] - hot[v] for v in VARIANTS},
                  "packed_vs_production_pct": 100 * (1 - cold[c]["fp4_implicit"] / cold[c]["production_fp16"]),
                  "packed_faster": cold[c]["fp4_implicit"] < cold[c]["production_fp16"],
                  "int8_fastest": order(cold[c])[0] == "int8_best", "order": order(cold[c])}
    out["rule_packed_faster_all"] = all(out[c]["packed_faster"] for c in CONFIGS)
    out["rule_int8_fastest_all"] = all(out[c]["int8_fastest"] for c in CONFIGS)
    return out


def g2():
    slow = frame_ms("g2-1500mhz")
    out = {}
    for c in CONFIGS:
        m = slow[c]
        out[c] = {"ms": m, "slowdown_vs_x3": {v: m[v] / X3[c]["frame"]["ms"][v] for v in VARIANTS},
                  "packed_vs_production_pct": 100 * (1 - m["fp4_implicit"] / m["production_fp16"]),
                  "order": order(m),
                  "holds": m["int8_best"] < m["fp4_implicit"] < m["production_fp16"]}
    out["rule_holds_all"] = all(out[c]["holds"] for c in CONFIGS)
    return out


def g3():
    out = {}
    for c in CONFIGS:
        out[c] = {}
        for v in VARIANTS:
            lines = (HERE / "g3-dram" / f"{c}-{v}.csv").read_text().splitlines()
            rows = csv.DictReader(l for l in lines if l.startswith('"'))
            tot = {"dram__bytes_read.sum": 0.0, "dram__bytes_write.sum": 0.0}
            kernels = 0
            for r in rows:
                assert r["Metric Unit"] == "byte", r["Metric Unit"]
                tot[r["Metric Name"]] += float(r["Metric Value"].replace(",", ""))
                kernels += r["Metric Name"] == "dram__bytes_read.sum"
            out[c][v] = {"mb_per_frame": (tot["dram__bytes_read.sum"] + tot["dram__bytes_write.sum"]) / 3 / 1e6,
                         "read_mb": tot["dram__bytes_read.sum"] / 3 / 1e6, "kernels_per_frame": kernels / 3}
        out[c]["best_fp16_fewer_bytes"] = out[c]["fp16_best"]["mb_per_frame"] < out[c]["production_fp16"]["mb_per_frame"]
    return out


if __name__ == "__main__":
    res = {"G1": g1(), "G2": g2(), "G3": g3()}
    (HERE / "g_results.json").write_text(json.dumps(res, indent=1) + "\n")
    for c in CONFIGS:
        g = res["G1"][c]
        print(c, "G1", {v: round(x, 2) for v, x in g["cold_ms"].items()}, "cold-hot",
              {v: round(x, 3) for v, x in g["cold_minus_hot_ms"].items()}, round(g["packed_vs_production_pct"], 1), g["order"])
        g = res["G2"][c]
        print(c, "G2", {v: round(x, 2) for v, x in g["ms"].items()}, round(g["packed_vs_production_pct"], 1), g["order"],
              {v: round(x, 2) for v, x in g["slowdown_vs_x3"].items()})
        print(c, "G3", {v: (round(x["mb_per_frame"], 1), x["kernels_per_frame"]) for v, x in res["G3"][c].items() if v in VARIANTS})
    print("G1 rules", res["G1"]["rule_packed_faster_all"], res["G1"]["rule_int8_fastest_all"], "G2 rule", res["G2"]["rule_holds_all"])
