"""Score A4 (STATUS 2026-12-04, pre-registered): the remote-desktop-free reruns, with the original scorers' rules.
X3h: score_x.py's three-level bootstrap and claim rule on x3h-day{A,B}-s{1,2,3}; headless minus X3 per variant.
Y1b/Y1c: score_y.py on y1b-run*/y1c-s*. G1/G2: g_analysis.py rules against X3h. A2: CUTLASS conv + measured packing
against our packed FP4 per chain (a2/). Missing inputs are reported as pending. CPU, bmq:latest. Writes a4_results.json.
  python experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_score.py"""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).parent
PB = HERE.parent.parent


def module(name, path, here=None):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(m)
    if here is not None:
        m.HERE = here
    return m


sx = module("score_x", PB / "2026-11-25-best-baselines/score_x.py")
CONFIGS, VARIANTS = sx.CONFIGS, sx.VARIANTS
X3_OLD = json.loads((PB / "2026-11-25-best-baselines/score_x.json").read_text())["X3"]


def x3h():
    days = {d: [s for s in (1, 2, 3) if (HERE / f"x3h-day{d}-s{s}" / "summary.json").exists()] for d in "ABC"}  # C: 2026-12-07
    days = {d: ss for d, ss in days.items() if ss}
    if not days:
        raise FileNotFoundError("no x3h session")
    out = {"days": days}
    for c in CONFIGS:
        loaded = {d: [sx.load(HERE / f"x3h-day{d}-s{s}" / f"{c}.csv") for s in ss] for d, ss in days.items()}
        res = {}
        for name, idx in (("frame", 0), ("backbone", 1)):
            fn = lambda d, s, v: loaded[d][s][idx](v)
            ms = {v: float(np.mean([fn(d, s, v).mean() for d in days for s in range(len(days[d]))])) for v in VARIANTS}
            res[name] = {"ms": ms, "minus_x3_ms": {v: ms[v] - X3_OLD[c][name]["ms"][v] for v in VARIANTS},
                         "minus_x3_pct": {v: 100 * (ms[v] / X3_OLD[c][name]["ms"][v] - 1) for v in VARIANTS}}
            for pair, (a, b) in sx.PAIRS.items():
                diffs = [[fn(d, s, a) - fn(d, s, b) for s in range(len(days[d]))] for d in days]
                by_day = {d: float(np.mean([x.mean() for x in diffs[i]])) for i, d in enumerate(days)}
                ci = sx.three_level(diffs) if len(days) > 1 else [float(x) for x in np.percentile(
                    [np.mean([np.random.default_rng(k).choice(x, len(x)).mean() for x in diffs[0]]) for k in range(2000)], (2.5, 97.5))]
                old = X3_OLD[c][name][pair]
                res[name][pair] = {"ms": float(np.mean(list(by_day.values()))), "ci95": ci, "by_day": by_day,
                                   "holds": ci[1] < 0 and all(v < 0 for v in by_day.values()),
                                   "x3_ms": old["ms"], "x3_holds": old["holds"],
                                   "same_sign_as_x3": np.sign(np.mean(list(by_day.values()))) == np.sign(old["ms"])}
        out[c] = res
    out["claims"] = {pair: {c: out[c]["frame"][pair]["holds"] for c in cs} for pair, cs in sx.CLAIMS.items()}
    out["int8_faster_than_packed_all"] = all(
        out[c]["frame"]["packed_minus_int8_best"]["ci95"][0] > 0 for c in CONFIGS)
    out["x3_holding_pairs_keep_sign"] = all(
        out[c][n][p]["same_sign_as_x3"] for c in CONFIGS for n in ("frame",) for p in sx.PAIRS if out[c][n][p]["x3_holds"])
    return out


def y():
    sy = module("score_y_a4", PB / "2026-12-02-controlled/score_y.py", HERE)
    res = {}
    for name, fn in (("Y1b", sy.y1b), ("Y1c", sy.y1c)):
        try:
            res[name] = fn()
        except FileNotFoundError as e:
            res[name] = {"pending": str(e)}
    old = json.loads((PB / "2026-12-02-controlled/score_y.json").read_text())
    if "pending" not in res["Y1b"]:
        res["Y1b"]["minus_contaminated_ms"] = {c: {k: res["Y1b"][c]["total_ms"][k] - old["Y1b"][c]["total_ms"][k]
                                                   for k in res["Y1b"][c]["total_ms"]} for c in CONFIGS}
        res["Y1b"]["trt_int8_below_packed_fp4_all"] = all(
            res["Y1b"][c]["total_ms"]["trt_int8"] < res["Y1b"][c]["total_ms"]["packed_fp4"] for c in CONFIGS)
    return res


def g(x3_now):
    gm = module("g_a4", PB / "2026-12-03-review-fixes/g_analysis.py", HERE)
    gm.X3 = x3_now  # cold minus hot and slowdowns against the headless X3h
    res = {}
    for name, fn in (("G1", gm.g1), ("G2", gm.g2)):
        try:
            res[name] = fn()
        except FileNotFoundError as e:
            res[name] = {"pending": str(e)}
    return res


def a2():
    cut = json.loads((HERE / "a2" / "cutlass.json").read_text())
    ours = json.loads((HERE / "a2" / "y1b-same" / "bench.json").read_text())
    pack = json.loads((HERE / "a2" / "pack.json").read_text())
    res, configs = {}, {}
    for config, rows in cut["configs"].items():
        tot = {"ours": 0.0, "cutlass_measured": 0.0, "cutlass_conv": 0.0, "trt_int8": 0.0}
        for block in sorted({r["block"] for r in rows}):
            conv = sum(r["us"] for r in rows if r["block"] == block) / 1e3
            mine = {r["kernel"]: r["median_ms"] for r in ours[config]["chains"] if r["block"] == block}
            pk = pack[f"{config}/{block}"]["total_ms"]
            res[f"{config}/{block}"] = {"cutlass_conv_ms": conv, "pack_measured_ms": pk, "cutlass_measured_ms": conv + pk,
                                        **{k + "_ms": v for k, v in mine.items()},
                                        "ours_wins": mine["packed_fp4"] < conv + pk}
            for k, v in (("ours", mine["packed_fp4"]), ("cutlass_measured", conv + pk), ("cutlass_conv", conv),
                         ("trt_int8", mine["trt_int8"])):
                tot[k] += v
        configs[config] = tot
    lose = sum(not r["ours_wins"] for r in res.values())
    return {"chains": res, "totals_ms": configs, "cutlass_wins_chains": lose, "of": len(res),
            "pred_cutlass_wins_ge7": lose >= 7,
            "pred_trt_int8_below_cutlass_all": all(t["trt_int8"] < t["cutlass_measured"] for t in configs.values())}


if __name__ == "__main__":
    score = {}
    try:
        score["X3h"] = x3h()
    except FileNotFoundError as e:
        score["X3h"] = {"pending": str(e)}
    score.update(y())
    if "pending" not in score["X3h"]:
        score.update(g({c: score["X3h"][c] for c in CONFIGS}))
    try:
        score["A2"] = a2()
    except FileNotFoundError as e:
        score["A2"] = {"pending": str(e)}
    (HERE / "a4_results.json").write_text(json.dumps(score, indent=1, default=bool) + "\n")
    print(json.dumps(score, indent=1, default=bool)[:5000])
