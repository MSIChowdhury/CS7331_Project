"""Score the Y campaign (STATUS 2026-12-02, pre-registered). CPU, bmq:latest. Writes score_y.json.
  python experiments/phase_b/2026-12-02-controlled/score_y.py
Y1b chain totals over 3 locked runs; Y1c two-level bootstrap (sessions, then frames), a claim holds if the 95% CI
excludes 0 and all 3 session means share its sign; Y1d and Y3 accuracies; Y2 kernel categories and energy over 3
locked sessions; Y5 accuracy where the widened grid changed the pick."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).parent
BEST = HERE.parent / "2026-11-25-best-baselines"
IMPL = HERE.parent / "2026-11-22-implicit-conv"
REV = HERE.parent / "2026-11-24-reviewer-revision"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


sx = module("score_x", BEST / "score_x.py")
CONFIGS, SEEDS, acc = sx.CONFIGS, sx.SEEDS, sx.accuracy_value
RUNS = (1, 2, 3)
KERNELS = ("trt_fp16", "trt_int8", "packed_int8", "packed_fp4")
VARIANTS = ("fp16_best", "int8_best", "int8_packed", "fp4_implicit")
PAIRS = {"int8_packed_minus_fp4_implicit": ("int8_packed", "fp4_implicit"),
         "int8_packed_minus_int8_best": ("int8_packed", "int8_best"),
         "fp4_implicit_minus_int8_best": ("fp4_implicit", "int8_best"),
         "int8_best_minus_fp16_best": ("int8_best", "fp16_best")}


def y1b():
    runs = [json.loads((HERE / f"y1b-run{n}" / "bench.json").read_text()) for n in RUNS]
    out = {}
    for c in CONFIGS:
        tot = {k: [r[c]["total_ms"][k] for r in runs] for k in KERNELS}
        mean = {k: float(np.mean(v)) for k, v in tot.items()}
        out[c] = {"total_ms_by_run": tot, "total_ms": mean, "spread_ms": {k: float(np.ptp(v)) for k, v in tot.items()},
                  "fp4_vs_int8_packed": mean["packed_fp4"] - mean["packed_int8"],
                  "packed_int8_vs_trt_int8": mean["packed_int8"] - mean["trt_int8"]}
        out[c]["kernel_design_dominates"] = abs(out[c]["fp4_vs_int8_packed"]) < abs(out[c]["packed_int8_vs_trt_int8"])
    out["rule_holds"] = sum(out[c]["kernel_design_dominates"] for c in CONFIGS) >= 3  # registered: >= 3 of 4
    return out


def y1c():
    out = {}
    for c in CONFIGS:
        loaded = [sx.load(HERE / f"y1c-s{n}" / f"{c}.csv") for n in RUNS]
        res = {}
        for name, idx in (("frame", 0), ("backbone", 1)):
            res[name] = {"ms": {v: float(np.mean([l[idx](v).mean() for l in loaded])) for v in VARIANTS}}
            for pair, (a, b) in PAIRS.items():
                diffs = [l[idx](a) - l[idx](b) for l in loaded]
                by_s = [float(x.mean()) for x in diffs]
                ci = sx.three_level([diffs])  # one "day": sessions, then frames
                sign = np.sign(np.mean(by_s))
                res[name][pair] = {"ms": float(np.mean(by_s)), "ci95": ci, "by_session": by_s,
                                   "holds": (ci[0] > 0 or ci[1] < 0) and all(np.sign(x) == sign for x in by_s)}
        out[c] = res
    out["clocks"] = {}
    for n in RUNS:
        import csv
        rows = list(csv.DictReader((HERE / f"y1c-s{n}" / "gpu_monitor.csv").open()))
        key = next(k for k in rows[0] if "graphics" in k.lower() or k.lower().startswith("clock"))
        vals = np.array([float(r[key]) for r in rows if r[key] not in ("", "None")])
        out["clocks"][n] = [float(x) for x in np.percentile(vals, (5, 50, 95))]
    return out


def y1d_y3():
    y1d = {c: {"int8_best": acc(BEST / "accuracy-int8_best" / c / "accuracy.json"),
               "int8_packed": acc(HERE / "accuracy-int8_packed" / c / "accuracy.json")} for c in CONFIGS}
    for v in y1d.values():
        v["diff"] = v["int8_packed"] - v["int8_best"]; v["within_0p3"] = abs(v["diff"]) <= 0.3
    final = {r["config"]: r["accuracy"] for r in json.loads(Path("results/csvs/final_results.json").read_text())}
    fp4 = final["second_kitti"]["packed_fine_tuned"]  # seed 7331, the weights e2e.py --qat loads
    fp16 = 78.62  # registered reference: production FP16 SECOND, Car AP_R11 moderate (STATUS 2026-12-02)
    y3 = {"fp4_all": fp4, "fp16_reference": fp16, "groups": {}}
    for d in sorted((HERE / "y3").iterdir()):
        a = acc(d / "accuracy.json")
        y3["groups"][d.name] = {"ap": a, "recovered": (a - fp4) / (fp16 - fp4)}
        y3["groups"][d.name]["explains"] = y3["groups"][d.name]["recovered"] >= 0.5
    full = y3["groups"]["backbone_3d+backbone_2d.blocks+backbone_2d.deblocks"]["ap"]
    y3["sanity_within_0p3"] = abs(full - fp16) <= 0.3
    return {"Y1d": y1d, "Y1d_holds": all(v["within_0p3"] for v in y1d.values()), "Y3": y3}


def y2():
    sys.path.insert(0, str(REV))  # score_e imports score from its own directory
    se = module("score_e", REV / "score_e.py")
    kinds = {}
    for n in RUNS:
        for c, variants in json.loads((HERE / f"y2-x7-s{n}" / "kernels.json").read_text()).items():
            for v, rec in variants.items():
                d = kinds.setdefault(c, {}).setdefault(v, {"gpu_ms_per_frame": [], "by_kind_ms": {}})
                d["gpu_ms_per_frame"].append(rec["gpu_ms_per_frame"])
                by = {}
                for k in rec["kernels"]:
                    by[se.kind(k["name"])] = by.get(se.kind(k["name"]), 0.0) + k["ms_per_frame"]
                for k, ms in by.items():
                    d["by_kind_ms"].setdefault(k, [0.0] * (n - 1)).append(ms)
                for k in d["by_kind_ms"]:  # a category absent in this session counts as 0
                    d["by_kind_ms"][k] += [0.0] * (n - len(d["by_kind_ms"][k]))
    for c in kinds:
        for d in kinds[c].values():
            d["mean_gpu_ms"] = float(np.mean(d["gpu_ms_per_frame"])); d["sd_gpu_ms"] = float(np.std(d["gpu_ms_per_frame"], ddof=1))
            d["mean_by_kind_ms"] = {k: float(np.mean(v)) for k, v in d["by_kind_ms"].items()}
    energy = {}
    for n in RUNS:
        s = json.loads((HERE / f"y2-energy-s{n}" / "summary.json").read_text())
        for c in CONFIGS:
            energy.setdefault(c, []).append(s[c]["implicit_over_production_total"])
    energy = {c: {"by_session": v, "mean_ratio": float(np.mean([x[0] for x in v])),
                  "range": [float(min(x[0] for x in v)), float(max(x[0] for x in v))]} for c, v in energy.items()}
    return {"kernels": kinds, "energy": energy}


def y7():
    """SECOND mixed precision (fp4_mixed), 3 locked sessions, same rule as Y1c."""
    loaded = [sx.load(HERE / f"y7-s{n}" / "second_kitti.csv")[0] for n in RUNS]
    variants = ("fp16_best", "int8_best", "fp4_implicit", "fp4_mixed")
    out = {"ms": {v: float(np.mean([f(v).mean() for f in loaded])) for v in variants}}
    for b in ("fp4_implicit", "fp16_best", "int8_best"):
        diffs = [f("fp4_mixed") - f(b) for f in loaded]
        by_s = [float(x.mean()) for x in diffs]
        ci = sx.three_level([diffs])
        out[f"fp4_mixed_minus_{b}"] = {"ms": float(np.mean(by_s)), "ci95": ci, "by_session": by_s,
                                       "holds": (ci[0] > 0 or ci[1] < 0) and len({np.sign(x) for x in by_s}) == 1}
    return out


def y8():
    out = {}
    for n in RUNS:
        sm = json.loads((HERE / f"y8-s{n}" / "summary.json").read_text())
        for c in CONFIGS:
            for k in ("int8_over_production_total", "int8_over_implicit_total", "implicit_over_production_total"):
                out.setdefault(c, {}).setdefault(k, []).append(sm[c][k])
    for c in CONFIGS:
        for k in list(out[c]):
            out[c][k + "_mean"] = float(np.mean([x[0] for x in out[c][k]]))
    return out


def y5():
    sel = json.loads((HERE / "y5_select.json").read_text())
    final = {r["config"]: r["accuracy"] for r in json.loads(Path("results/csvs/final_results.json").read_text())}
    old = lambda s, c: final[c]["packed_fine_tuned"] if s == 7331 else acc(IMPL / f"accuracy-qat-seed{s}" / c / "accuracy.json")
    out = {}
    for c in CONFIGS:
        before, after = [], []
        for s in SEEDS:
            pick = sel["fp4"][str(s)][c]
            before.append(old(s, c))
            after.append(acc(IMPL / f"accuracy-{pick['qat_dir']}" / c / "accuracy.json") if pick["changed"] else old(s, c))
        out[c] = {"before": before, "after": after, "changed": [sel["fp4"][str(s)][c]["changed"] for s in SEEDS],
                  "mean_before": float(np.mean(before)), "sd_before": float(np.std(before, ddof=1)),
                  "mean_after": float(np.mean(after)), "sd_after": float(np.std(after, ddof=1))}
    out["int8_changed"] = sel["summary"]["int8_changed"]; out["fp4_changed"] = sel["summary"]["fp4_changed"]
    return out


if __name__ == "__main__":
    score = {"Y7": y7(), "Y8": y8(), "Y1b": y1b(), "Y1c": y1c(), **y1d_y3(), "Y2": y2(), "Y5": y5(),
             "Y4": json.loads((HERE / "y4_prediction.json").read_text())["predicted_breakeven_n"]}
    (HERE / "score_y.json").write_text(json.dumps(score, indent=1) + "\n")
    print(json.dumps({k: v for k, v in score.items() if k != "Y2"}, indent=1)[:9000])
