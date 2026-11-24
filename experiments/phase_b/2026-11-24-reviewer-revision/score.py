"""Score R1-R4 of the 2026-11-24 registration (STATUS). Writes score.json and prints a text summary.
  python experiments/phase_b/2026-11-24-reviewer-revision/score.py   (bmq:latest, CPU only)"""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
CONFIGS = ["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"]
CLAIMED = ["pointpillars_kitti", "second_kitti", "dsvt_kitti"]  # R1: PP nuScenes is reported, not claimed


def load(path):
    get = {}
    for r in csv.DictReader(path.open()):
        get[(r["frame_id"], r["variant"], r["measurement"])] = float(r["wall_median_ms"])
    frames = sorted({k[0] for k in get})
    frame = lambda v: np.array([get[(f, v, "full")] for f in frames])
    back = lambda v: np.array([get[(f, v, "full")] - get[(f, v, "ablation")] for f in frames])
    return frame, back


def two_level(per_session, n=4000, seed=7331):
    """Resample sessions with replacement, then frames within each chosen session; mean of the pooled draw."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        picks = rng.integers(len(per_session), size=len(per_session))
        out[i] = np.mean([rng.choice(per_session[j], len(per_session[j])).mean() for j in picks])
    return [float(x) for x in np.percentile(out, (2.5, 97.5))]


def r1():
    sessions = [HERE / f"session{s}" for s in (1, 2, 3)]
    res = {}
    for c in CONFIGS:
        loaded = [load(s / f"{c}.csv") for s in sessions]
        d = [f("fp4_implicit") - f("production_fp16") for f, _ in loaded]
        db = [b("fp4_implicit") - b("production_fp16") for _, b in loaded]
        res[c] = {"session_frame_ms": {v: [float(f(v).mean()) for f, _ in loaded]
                                       for v in ("production_fp16", "fp4_f3", "fp4_implicit")},
                  "session_backbone_ms": {v: [float(b(v).mean()) for _, b in loaded]
                                          for v in ("production_fp16", "fp4_f3", "fp4_implicit")},
                  "frame_diff_ms": float(np.mean([x.mean() for x in d])), "frame_diff_ci95": two_level(d),
                  "backbone_diff_ms": float(np.mean([x.mean() for x in db])), "backbone_diff_ci95": two_level(db),
                  "relative_frame_change": float(np.mean([x.mean() for x in d]) /
                                                 np.mean([f("production_fp16").mean() for f, _ in loaded]))}
        res[c]["holds"] = res[c]["frame_diff_ci95"][1] < 0
    res["claim_holds"] = all(res[c]["holds"] for c in CLAIMED)
    mon = {}
    for s in sessions:
        rows = list(csv.DictReader((s / "gpu_monitor.csv").open()))
        busy = [r for r in rows if float(r["power_w"]) > 60]  # samples while kernels run, not idle gaps
        g = np.array([float(r["graphics_mhz"]) for r in busy])
        reasons = {}
        for r in busy:
            reasons[r["clock_event_reasons"]] = reasons.get(r["clock_event_reasons"], 0) + 1
        mon[s.name] = {"samples": len(rows), "busy_samples": len(busy),
                       "graphics_mhz_p5_p50_p95": [float(x) for x in np.percentile(g, (5, 50, 95))],
                       "temp_c_max": max(float(r["temp_c"]) for r in rows),
                       "power_w_max": max(float(r["power_w"]) for r in rows),
                       "max_compute_processes": max(int(r["compute_processes"]) for r in rows),
                       "clock_event_reasons_busy": reasons}
    res["monitor"] = mon
    return res


def r2():
    s = json.loads((HERE / "attribution" / "summary.json").read_text())
    out = {}
    for c, v in s.items():
        b = v["backbone_ms"]
        gain = b["fp4_f3"] - b["fp4_implicit"]
        out[c] = {"backbone_ms": b, "fused_to_roundtrip_ms": b["fp4_f3"] - b["fp4_roundtrip"],
                  "roundtrip_to_packed_ms": b["fp4_roundtrip"] - b["fp4_implicit"],
                  "share_from_implicit_addressing": (b["fp4_f3"] - b["fp4_roundtrip"]) / gain if gain else None}
    return out


def r3():
    rows = json.loads((HERE / "kernels" / "kernel_ablation.json").read_text())["rows"]
    wide = [r for r in rows if r["cout"] >= 128]
    wins = [r["index"] for r in wide if r["pc_chain_ms"] < r["trt_fp16_best_ms"]]
    ratio = lambda a, b: float(np.exp(np.mean([np.log(r[a] / r[b]) for r in rows])))
    return {"shapes": len(rows), "wide_shapes": len(wide), "pc_beats_trt_on": wins,
            "claim_holds": len(wins) * 2 >= len(wide),
            "geomean_ratio_vs_pc_chain": {k: ratio(k, "pc_chain_ms") for k in rows[0]
                                          if k.endswith("_ms") and k != "pc_chain_ms"}}


def r4():
    out = {}
    for f in sorted((HERE / "traffic").glob("shape*-*.csv")):
        shape, variant = f.stem.split("-", 1)
        lines = [l for l in f.read_text().splitlines() if l.startswith('"')]
        tot = {"read": 0.0, "write": 0.0, "time_ns": 0.0, "kernels": 0}
        for r in csv.DictReader(lines):
            unit = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "nsecond": 1, "usecond": 1e3, "msecond": 1e6}
            v = float(r["Metric Value"].replace(",", "")) * unit.get(r["Metric Unit"], 1)
            key = {"dram__bytes_read.sum": "read", "dram__bytes_write.sum": "write",
                   "gpu__time_duration.sum": "time_ns"}[r["Metric Name"]]
            tot[key] += v
            tot["kernels"] += key == "time_ns"
        out.setdefault(shape, {})[variant] = tot
    return out


if __name__ == "__main__":
    score = {"R1": r1(), "R2": r2(), "R3": r3(), "R4": r4()}
    (HERE / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    R1 = score["R1"]
    for c in CONFIGS:
        x = R1[c]
        print(f"R1 {c:22s} frame diff {x['frame_diff_ms']:+.2f} ms {x['frame_diff_ci95']} "
              f"({100 * x['relative_frame_change']:+.1f}%), backbone {x['backbone_diff_ms']:+.2f} {x['backbone_diff_ci95']}"
              f" holds={x['holds']}; prod per session {[round(v, 2) for v in x['session_frame_ms']['production_fp16']]}")
    print("R1 claim holds:", R1["claim_holds"])
    print("R1 monitor:", json.dumps(R1["monitor"]))
    for c, x in score["R2"].items():
        print(f"R2 {c:22s} backbone {json.dumps({k: round(v, 3) for k, v in x['backbone_ms'].items()})} "
              f"share from implicit addressing {x['share_from_implicit_addressing']:.2f}")
    R3 = score["R3"]
    print(f"R3 pc_chain beats TRT on {len(R3['pc_beats_trt_on'])}/{R3['wide_shapes']} wide shapes {R3['pc_beats_trt_on']}"
          f" holds={R3['claim_holds']}")
    print("R3 geomean time / pc_chain:", json.dumps({k: round(v, 2) for k, v in R3["geomean_ratio_vs_pc_chain"].items()}))
    for s, vs in score["R4"].items():
        print("R4", s, json.dumps({v: [round(t["read"] / 1e6, 1), round(t["write"] / 1e6, 1), t["kernels"]]
                                   for v, t in vs.items()}), "(MB read, MB write, kernels)")
