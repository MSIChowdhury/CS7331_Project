"""Score the open review items (STATUS 2026-12-07, pre-registered). CPU, bmq:latest.
  X1 (xcheck/): ablation stage cost (full - stage ablated) vs the stage timed alone on its cached input, per config and
     variant (means over the 30 frames). XS1: the dominant stage agrees in all 16 cells. XS2: direct stages sum to within
     10% of the full frame in every cell.
  X3 (frontier-s{1,2}-<config>/): frame latency of every B2 point pooled over both sessions (per-frame medians), with a
     frame-bootstrap 95% interval per point; B2 P3 (every timed mix faster than best FP16) and P4 (best INT8 at least as
     accurate as and faster than every FP4 point, on >= 3 of 4) rescored; writes frontier_results.json in the
     b2_results.json format (configs -> {fp16_best, int8_best, fp4_implicit, groups}) for scripts/render_pareto.py.
  X4 (cutlass-port/x4_results.json): CUTLASS chain with the ported NVFP4-output epilogue vs A2's TensorRT INT8 chain
     total; XC1: faster on >= 3 of 4. Added epilogue cost = X4 total - A2 CUTLASS conv chain (FP16 out, no packing),
     checked against the r1_bound.json budget; frame_estimate swaps our packed chains for X4 in the packed-FP4 frame.
  python experiments/phase_b/2026-12-07-open/score_open.py"""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
B2 = json.loads((HERE.parent / "2026-12-03-iiswc/b2-mixed/b2_results.json").read_text())["configs"]
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
STAGES = ("preprocess", "encode", "backbone", "head_nms")


def x4():
    x = json.loads((HERE / "cutlass-port/x4_results.json").read_text())
    a4 = json.loads((HERE.parent / "2026-12-03-iiswc/a4-headless/a4_results.json").read_text())
    bound = json.loads((HERE.parent / "2026-12-03-iiswc/r1_bound.json").read_text())
    out, wins = {}, 0
    for c in CONFIGS:
        t, f = a4["A2"]["totals_ms"][c], a4["X3h"][c]["frame"]["ms"]
        tot = x[c]["total_ms"]
        added = tot - t["cutlass_conv"]
        r = {"x4_ms": tot, "trt_int8_ms": t["trt_int8"], "ours_packed_fp4_ms": t["ours"], "gate_passed": x[c]["gate_passed"],
             "beats_trt_int8": tot < t["trt_int8"], "added_epilogue_ms": added, "budget_ms": bound[c]["epilogue_vs_trt"],
             "bound_predicts_win": added < bound[c]["epilogue_vs_trt"],
             "frame_estimate_ms": f["fp4_implicit"] - t["ours"] + tot, "int8_best_frame_ms": f["int8_best"]}
        r["bound_correct"] = r["bound_predicts_win"] == r["beats_trt_int8"]
        wins += r["beats_trt_int8"] and r["gate_passed"]
        out[c] = r
    out.update(XC1_holds=wins >= 3, XC1_configs=wins)
    return out


def x1():
    s = json.loads((HERE / "xcheck/summary.json").read_text())
    out, xs1, xs2 = {}, True, True
    for c in CONFIGS:
        for v, m in s[c]["condition_ms"].items():
            abl = {st: m["full"] - m["ablation" if st == "backbone" else f"ablation_{st}"] for st in STAGES}
            dir_ = {st: m[f"direct_{st}"] for st in STAGES}
            da, dd = max(abl, key=abl.get), max(dir_, key=dir_.get)
            ratio = sum(dir_.values()) / m["full"]
            out[f"{c}|{v}"] = {"full_ms": m["full"], "ablation_ms": abl, "direct_ms": dir_, "dominant_ablation": da,
                               "dominant_direct": dd, "direct_sum_over_frame": ratio,
                               "max_stage_diff_ms": max(abs(abl[st] - dir_[st]) for st in STAGES)}
            xs1 &= da == dd
            xs2 &= abs(ratio - 1) <= 0.10
    out["XS1_holds"], out["XS2_holds"] = xs1, xs2
    return out


def frames(c):
    """{variant: per-frame median ms} pooled over both sessions (frame order kept per session)."""
    pooled = {}
    for s in (1, 2):
        rows = list(csv.DictReader((HERE / f"frontier-s{s}-{c}" / f"{c}.csv").open()))
        for r in rows:
            if r["measurement"] == "full":
                pooled.setdefault(r["variant"], []).append(float(r["wall_median_ms"]))
    return {v: np.array(x) for v, x in pooled.items()}


def ci(x):
    rng = np.random.default_rng(7331)
    return [float(v) for v in np.percentile(rng.choice(x, (2000, len(x))).mean(1), (2.5, 97.5))]


def x3():
    out, p3, p4n = {"configs": {}}, True, 0
    for c in CONFIGS:
        f, b = frames(c), B2[c]
        point = lambda v, acc: {"frame_ms": float(f[v].mean()), "ci95": ci(f[v]), "accuracy": acc}
        r = {k: point(k, b[k]["accuracy"]) for k in ("fp16_best", "int8_best", "fp4_implicit")}
        r["production_fp16"] = {"frame_ms": float(f["production_fp16"].mean()), "ci95": ci(f["production_fp16"])}
        r["groups"] = {}
        for g, gb in b["groups"].items():
            key = f"fp4_mixed:{g}"
            if key in f:
                d = f[key] - f["fp16_best"]
                r["groups"][g] = {**point(key, gb["accuracy"]), "minus_fp16_best_ms": float(d.mean()), "minus_fp16_best_ci95": ci(d),
                                  "gap_recovered": gb["gap_recovered"]}
            else:  # DSVT backbone_3d: accuracy only, as in B2
                r["groups"][g] = {"frame_ms": None, "accuracy": gb["accuracy"], "gap_recovered": gb["gap_recovered"]}
        timed = [x for x in r["groups"].values() if x["frame_ms"] is not None]
        p3 &= all(x["frame_ms"] < r["fp16_best"]["frame_ms"] for x in timed)
        fp4_points = [(r["fp4_implicit"]["accuracy"], r["fp4_implicit"]["frame_ms"])] + [(x["accuracy"], x["frame_ms"]) for x in timed]
        dom = all(r["int8_best"]["accuracy"] >= a and r["int8_best"]["frame_ms"] < ms for a, ms in fp4_points)
        p4n += dom
        r["int8_dominates_fp4"] = dom
        r["mixes_slower_than_fp16_best"] = [g for g, x in r["groups"].items() if x["frame_ms"] is not None and x["frame_ms"] >= r["fp16_best"]["frame_ms"]]
        out["configs"][c] = r
    out.update(P3_holds=p3, P4_holds=p4n >= 3, P4_configs=p4n, B2_P3_was=False, B2_P4_was=True)
    out["XF_holds"] = (out["P3_holds"] is False) and (out["P4_holds"] is True)
    return out


if __name__ == "__main__":
    res = {}
    for name, fn in (("X1", x1), ("X3", x3), ("X4", x4)):
        try:
            res[name] = fn()
        except FileNotFoundError as e:
            res[name] = {"pending": str(e)}
    (HERE / "open_results.json").write_text(json.dumps(res, indent=1, default=bool) + "\n")
    if "pending" not in res["X3"]:
        (HERE / "frontier_results.json").write_text(json.dumps(res["X3"], indent=1, default=bool) + "\n")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk.endswith("holds") or kk == "pending"}) for k, v in res.items()}, indent=1))
