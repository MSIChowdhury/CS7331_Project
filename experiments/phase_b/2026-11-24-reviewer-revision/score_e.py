"""Score E1, E2, E1b, E4 of the 2026-11-24 second-review registration (STATUS). Writes score_e.json, prints a summary.
  python experiments/phase_b/2026-11-24-reviewer-revision/score_e.py   (bmq:latest, CPU only)"""
import csv
import json
import re
from pathlib import Path
import numpy as np
from score import CONFIGS, two_level

HERE = Path(__file__).parent
STAGES = ("preprocess", "encode", "backbone", "head_nms")


def table(path):
    get = {}
    for r in csv.DictReader(path.open()):
        get[(r["frame_id"], r["variant"], r["measurement"])] = float(r["wall_median_ms"])
    return get, sorted({k[0] for k in get})


def e1():
    out = {}
    for c in CONFIGS:
        loaded = [table(HERE / f"e1-session{s}" / f"{c}.csv") for s in (1, 2, 3)]
        frame = lambda g, fs, v: np.array([g[(f, v, "full")] for f in fs])
        back = lambda g, fs, v: np.array([g[(f, v, "full")] - g[(f, v, "ablation")] for f in fs])
        res = {}
        for name, fn in (("frame", frame), ("backbone", back)):
            means = {v: float(np.mean([fn(g, fs, v).mean() for g, fs in loaded]))
                     for v in ("production_fp16", "fp4_implicit", "fp4_trt_chain")}
            d = [fn(g, fs, "fp4_implicit") - fn(g, fs, "fp4_trt_chain") for g, fs in loaded]
            t = [fn(g, fs, "fp4_trt_chain") - fn(g, fs, "production_fp16") for g, fs in loaded]
            res[name] = {"ms": means, "packed_minus_trt_chain_ms": float(np.mean([x.mean() for x in d])),
                         "packed_minus_trt_chain_ci95": two_level(d),
                         "trt_chain_minus_production_ms": float(np.mean([x.mean() for x in t])),
                         "trt_chain_minus_production_ci95": two_level(t),
                         "sessions_packed_minus_trt": [float(x.mean()) for x in d]}
        res["packed_below_trt_chain"] = res["frame"]["packed_minus_trt_chain_ci95"][1] < 0
        errs = [json.loads((HERE / f"e1-session{s}" / "summary.json").read_text())[c]["trt_chain_rel_l2_error"]
                for s in (1, 2, 3)]
        res["trt_chain_rel_l2_error_max"] = max(max(e) for e in errs)
        out[c] = res
    out["claim_holds"] = out["dsvt_kitti"]["packed_below_trt_chain"]
    return out


def e2():
    out = {}
    for c in CONFIGS:
        g, fs = table(HERE / "e2" / f"{c}.csv")
        key = lambda s: "ablation" if s == "backbone" else f"ablation_{s}"
        res = {}
        for v in ("production_fp16", "fp4_implicit"):
            full = np.array([g[(f, v, "full")] for f in fs])
            res[v] = {"frame_ms": float(full.mean()),
                      **{f"{s}_ms": float((full - np.array([g[(f, v, key(s))] for f in fs])).mean()) for s in STAGES},
                      "isolated_nms_ms": float(np.mean([g[(f, v, "isolated_nms")] for f in fs]))}
        res["packed_minus_production_ms"] = {k: res["fp4_implicit"][k] - res["production_fp16"][k]
                                             for k in res["production_fp16"]}
        out[c] = res
    return out


KINDS = (("trt/cudnn conv", r"xmma|sm\d+_|implicit_convolve|cudnn|fprop|conv(?!ert)|winograd|trt_"),
         ("packed FP4 conv", r"^implicit_conv\("),
         ("deconv", r"dgrad|deconv|transpose_conv|col2im"),
         ("copy/reformat", r"copy|reformat|Memcpy|Memset|cat|permute|contiguous|transpose"),
         ("elementwise", r"elementwise|vectorized|unrolled|reduce"))


def kind(name):
    n = name.lower()
    for label, pat in (KINDS[1], KINDS[0], KINDS[2], KINDS[3], KINDS[4]):
        if re.search(pat, n):
            return label
    return "other"


def e1b():
    raw = json.loads((HERE / "e1b" / "kernels.json").read_text())
    out = {}
    for c, variants in raw.items():
        out[c] = {}
        for v, rec in variants.items():
            by = {}
            for k in rec["kernels"]:
                by[kind(k["name"])] = by.get(kind(k["name"]), 0.0) + k["ms_per_frame"]
            out[c][v] = {"gpu_ms_per_frame": rec["gpu_ms_per_frame"], "by_kind_ms": by,
                         "top": [(k["name"][:90], round(k["ms_per_frame"], 4)) for k in rec["kernels"][:8]]}
    return out


def e4():
    sel = json.loads((HERE / "e4_select.json").read_text())
    val = {r["config"]: r["accuracy"] for r in json.loads(Path("results/csvs/final_results.json").read_text())}
    names = {"unequalized": "packed_unequalized", "equalized": "packed_equalized", "fine_tuned": "packed_fine_tuned"}
    out = {}
    for c in CONFIGS:
        best = max(names, key=lambda k: val[c][names[k]])
        out[c] = {"pick": sel[c]["pick"], "validation_best": best, "rel_mse": sel[c]["rel_mse"],
                  "pick_validation": val[c][names[sel[c]["pick"]]], "best_validation": val[c][names[best]],
                  "right": sel[c]["pick"] == best}
    out["claim_holds"] = sum(out[c]["right"] for c in CONFIGS) >= 3
    return out


if __name__ == "__main__":
    score = {"E1": e1(), "E2": e2(), "E1b": e1b(), "E4": e4()}
    (HERE / "score_e.json").write_text(json.dumps(score, indent=2) + "\n")
    print(json.dumps(score, indent=1))
