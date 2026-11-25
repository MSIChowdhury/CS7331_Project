"""Score the 2026-11-25 campaign (STATUS): X1, X2/X2b, X3, X4, X7 (and X6 via x6.py check). Writes score_x.json.
bmq:latest, CPU:  python experiments/phase_b/2026-11-25-best-baselines/score_x.py
X3 intervals: three-level bootstrap (days, then sessions within each drawn day, then frames within each session).
A claim holds if the pooled CI upper < 0 and each day's mean difference is < 0."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).parent
IMPL = HERE.parent / "2026-11-22-implicit-conv"
REV = HERE.parent / "2026-11-24-reviewer-revision"
CONFIGS = ["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"]
VARIANTS = ["production_fp16", "fp16_best", "int8_best", "fp4_f3", "fp4_implicit", "fp4_trt_chain"]
DAYS = {"A": [1, 2, 3], "B": [1, 2, 3]}
SEEDS = [7331, 7332, 7333, 7334]
PAIRS = {"packed_minus_production": ("fp4_implicit", "production_fp16"),       # A2'
         "packed_minus_trt_chain": ("fp4_implicit", "fp4_trt_chain"),          # E1'
         "packed_minus_fp16_best": ("fp4_implicit", "fp16_best"),              # X1
         "packed_minus_int8_best": ("fp4_implicit", "int8_best"),
         "fp16_best_minus_production": ("fp16_best", "production_fp16"),
         "int8_best_minus_fp16_best": ("int8_best", "fp16_best"),
         "trt_chain_minus_fp16_best": ("fp4_trt_chain", "fp16_best")}
CLAIMS = {"packed_minus_production": CONFIGS, "packed_minus_trt_chain": ["dsvt_kitti"],
          "packed_minus_fp16_best": ["dsvt_kitti"]}


def three_level(days, n=4000, seed=7331):
    """days: list (per day) of lists (per session) of per-frame difference arrays."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        draws = []
        for d in rng.integers(len(days), size=len(days)):
            sessions = days[d]
            for s in rng.integers(len(sessions), size=len(sessions)):
                x = sessions[s]
                draws.append(rng.choice(x, len(x)).mean())
        out[i] = np.mean(draws)
    return [float(x) for x in np.percentile(out, (2.5, 97.5))]


def load(path):
    get = {}
    for r in csv.DictReader(path.open()):
        get[(r["frame_id"], r["variant"], r["measurement"])] = float(r["wall_median_ms"])
    frames = sorted({k[0] for k in get})
    full = lambda v: np.array([get[(f, v, "full")] for f in frames])
    back = lambda v: np.array([get[(f, v, "full")] - get[(f, v, "ablation")] for f in frames])
    return full, back


def x3():
    out = {}
    for c in CONFIGS:
        loaded = {d: [load(HERE / f"x3-day{d}-s{s}" / f"{c}.csv") for s in ss] for d, ss in DAYS.items()}
        res = {}
        for name, idx in (("frame", 0), ("backbone", 1)):
            fn = lambda d, s, v: loaded[d][s][idx](v)
            res[name] = {"ms": {v: float(np.mean([fn(d, s, v).mean() for d in DAYS for s in range(len(DAYS[d]))]))
                                for v in VARIANTS},
                         "ms_by_day": {d: {v: float(np.mean([fn(d, s, v).mean() for s in range(len(DAYS[d]))]))
                                           for v in VARIANTS} for d in DAYS}}
            for pair, (a, b) in PAIRS.items():
                diffs = [[fn(d, s, a) - fn(d, s, b) for s in range(len(DAYS[d]))] for d in DAYS]
                by_day = {d: float(np.mean([x.mean() for x in diffs[i]])) for i, d in enumerate(DAYS)}
                ci = three_level(diffs)
                res[name][pair] = {"ms": float(np.mean(list(by_day.values()))), "ci95": ci, "by_day": by_day,
                                   "by_session": [float(x.mean()) for day in diffs for x in day],
                                   "holds": ci[1] < 0 and all(v < 0 for v in by_day.values())}
        out[c] = res
    out["claims"] = {pair: {c: out[c]["frame"][pair]["holds"] for c in cs} for pair, cs in CLAIMS.items()}
    errs = {}
    for d, ss in DAYS.items():
        for s in ss:
            summ = json.loads((HERE / f"x3-day{d}-s{s}" / "summary.json").read_text())
            for c in CONFIGS:
                for v, e in (summ[c].get("trt_rel_l2_error") or {}).items():
                    errs.setdefault(c, {}).setdefault(v, []).extend(e)
    out["trt_rel_l2_error_max"] = {c: {v: max(e) for v, e in d.items()} for c, d in errs.items()}
    out["clocks"] = clocks()
    return out


def clocks():
    """Graphics clock while timing, from the GPU monitor logs (5th / 50th / 95th percentile, MHz)."""
    res = {}
    for d, ss in DAYS.items():
        for s in ss:
            path = HERE / f"x3-day{d}-s{s}" / "gpu_monitor.csv"
            rows = list(csv.DictReader(path.open()))
            key = next(k for k in rows[0] if "graphics" in k.lower() or k.lower().startswith("clock"))
            vals = np.array([float(r[key]) for r in rows if r[key] not in ("", "None")])
            res[f"{d}{s}"] = [float(x) for x in np.percentile(vals, (5, 50, 95))]
    return res


def accuracy_value(path):
    rec = json.loads(Path(path).read_text())
    return rec["map"] if "map" in rec else rec["car_moderate_ap_r11"]


def matched_fp16(config):
    pipe, ds = {"pointpillars_kitti": ("pointpillars", "kitti"), "second_kitti": ("second", "kitti"),
                "pointpillars_nuscenes": ("pointpillars", "nuscenes"), "dsvt_kitti": ("dsvt", "kitti")}[config]
    metric = "nuScenes center-distance mAP (%)" if ds == "nuscenes" else "KITTI 3D AP_R11 strict IoU"
    for r in csv.DictReader(Path(f"results/csvs/phase_a_{pipe}_lowered_family_accuracy.csv").open()):
        if (r["backbone_precision"] == "fp16" and r["dataset"] == ds and r["accuracy_metric"] == metric
                and (ds == "nuscenes" or (r["metric_class"], r["metric_difficulty"]) == ("Car", "moderate"))):
            return float(r["map_metric"])
    raise KeyError(config)


def x1_x2():
    out = {}
    for c in CONFIGS:
        m = matched_fp16(c)
        f16 = accuracy_value(HERE / "accuracy-fp16_best" / c / "accuracy.json")
        ft = json.loads((HERE / "int8" / f"{c}-ft.json").read_text())
        out[c] = {"matched_fp16": m, "fp16_best": f16, "x1_gate": abs(f16 - m) <= 0.3,
                  "int8_ptq": accuracy_value(HERE / "accuracy-int8_ptq" / c / "accuracy.json"),
                  "int8_ptq_pick": json.loads((HERE / "int8" / f"{c}.json").read_text())["pick"],
                  "int8_best": accuracy_value(HERE / "accuracy-int8_best" / c / "accuracy.json"),
                  "int8_ft_calibrator": ft["picked_calibrator"], "int8_ft_lr": ft["picked_lr"]}
        out[c]["int8_best_minus_matched"] = out[c]["int8_best"] - m
        out[c]["x2b_within_1p5"] = out[c]["int8_best"] >= m - 1.5
    out["x1_gate_all"] = all(out[c]["x1_gate"] for c in CONFIGS)
    out["x2b_claim_holds"] = sum(out[c]["x2b_within_1p5"] for c in CONFIGS) >= 3
    return out


def x4():
    final = {r["config"]: r["accuracy"] for r in json.loads(Path("results/csvs/final_results.json").read_text())}
    out = {}
    for c in CONFIGS:
        vals = [final[c]["packed_fine_tuned"]] + [accuracy_value(IMPL / f"accuracy-qat-seed{s}" / c / "accuracy.json")
                                                   for s in SEEDS[1:]]
        out[c] = {"seeds": dict(zip(SEEDS, vals)), "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                  "unequalized": final[c]["packed_unequalized"], "original_fp4": final[c]["original_fp4"],
                  "production_fp16": final[c]["production_fp16"]}
    out["claim_a_dsvt_cost"] = sum(v < out["dsvt_kitti"]["unequalized"] for v in out["dsvt_kitti"]["seeds"].values()) >= 3
    out["claim_b_cnn_recover"] = all(v >= out[c]["original_fp4"] - 0.5 for c in CONFIGS[:3] for v in out[c]["seeds"].values())
    names = {"unequalized": "packed_unequalized", "equalized": "packed_equalized", "fine_tuned": None}
    hits = []
    for s in SEEDS:
        sel = json.loads((REV / ("e4_select.json" if s == 7331 else f"e4_select-seed{s}.json")).read_text())
        for c in CONFIGS:
            val = {"unequalized": final[c]["packed_unequalized"], "equalized": final[c]["packed_equalized"],
                   "fine_tuned": out[c]["seeds"][s]}
            hits.append({"seed": s, "config": c, "pick": sel[c]["pick"], "best": max(val, key=val.get),
                         "right": sel[c]["pick"] == max(val, key=val.get)})
    out["e4_rule"] = {"cases": hits, "right": sum(h["right"] for h in hits), "of": len(hits)}
    return out


def x7():
    spec = importlib.util.spec_from_file_location("score_e", REV / "score_e.py")
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REV))  # score_e imports score from its own directory
    spec.loader.exec_module(m)
    kinds = {}
    for c, variants in json.loads((HERE / "x7" / "kernels.json").read_text()).items():
        kinds[c] = {}
        for v, rec in variants.items():
            by = {}
            for k in rec["kernels"]:
                by[m.kind(k["name"])] = by.get(m.kind(k["name"]), 0.0) + k["ms_per_frame"]
            kinds[c][v] = {"gpu_ms_per_frame": rec["gpu_ms_per_frame"], "by_kind_ms": by}
    return kinds


if __name__ == "__main__":
    score = {}
    for name, fn in (("X3", x3), ("X1_X2", x1_x2), ("X4", x4), ("X7", x7)):
        try:
            score[name] = fn()
        except FileNotFoundError as e:  # partial scoring while the campaign runs
            score[name] = {"pending": str(e)}
    (HERE / "score_x.json").write_text(json.dumps(score, indent=2) + "\n")
    print(json.dumps(score, indent=1)[:6000])
