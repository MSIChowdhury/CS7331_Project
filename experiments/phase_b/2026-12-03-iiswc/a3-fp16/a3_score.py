"""Score A3 (STATUS 2026-12-04, pre-registered) against a3_prediction.json. R1 |predicted - measured| <= 3% of the
frame on >= 14 of 16 cells; R2 the dominant stage is the same for all 4 variants within each config, on all 4; R3 the
backbone share (measured) exceeds its X3h FP32-encoder share on every cell. Accuracy: FP16 encoder/head within 0.3
points of the FP32-encoder value for fp4_implicit and int8_best on all 4. Also the migration factor: the backbone
speedup (>1) or slowdown (<1) that would change the dominant stage, FP32 (step 1) vs FP16 encoder/head (step 3).
CPU.  python experiments/phase_b/2026-12-03-iiswc/a3-fp16/a3_score.py"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PB = HERE.parent.parent
IMPL, BEST = PB / "2026-11-22-implicit-conv", PB / "2026-11-25-best-baselines"
pred = json.loads((HERE / "a3_prediction.json").read_text())
s3 = json.loads((HERE / "s3" / "summary.json").read_text())
STAGES = ("preprocess", "encode", "backbone", "head_nms")


def stages(cond):
    return {"preprocess": cond["full"] - cond["ablation_preprocess"], "encode": cond["full"] - cond["ablation_encode"],
            "backbone": cond["full"] - cond["ablation"], "head_nms": cond["full"] - cond["ablation_head_nms"]}


def migration(st):
    others = {k: v for k, v in st.items() if k != "backbone"}
    top = max(others.values())
    return st["backbone"] / top  # > 1: backbone dominant, speedup needed; < 1: slowdown factor that makes it dominant


def acc(path):
    r = json.loads(Path(path).read_text())
    return r["map"] if "map" in r else r["car_moderate_ap_r11"]


def fp32_ref(c, v):
    if c == "pointpillars_nuscenes":
        return IMPL / "accuracy-qat" / c / "accuracy.json" if v == "fp4_implicit" else BEST / "accuracy-int8_best" / c / "accuracy.json"
    return HERE.parent / ("accuracy-qat-full-seed7331" if v == "fp4_implicit" else "accuracy-int8-full") / c / "accuracy.json"


out, r1, r2, r3, acc_ok = {"configs": {}}, 0, True, True, True
for c, pc in pred["configs"].items():
    cells, dom = {}, set()
    for v, p in pc["cells"].items():
        cond = s3[c]["condition_ms"][v]
        st = stages(cond)
        err = (p["predicted_frame_ms"] - cond["full"]) / cond["full"]
        share = st["backbone"] / cond["full"]
        d = max(st, key=st.get); dom.add(d)
        cells[v] = {"measured_frame_ms": cond["full"], "predicted_frame_ms": p["predicted_frame_ms"], "error": err,
                    "measured_stage_ms": st, "backbone_share": share, "x3h_backbone_share": p["x3h_backbone_share"],
                    "dominant": d, "predicted_dominant": p["predicted_dominant"], "migration_factor": migration(st)}
        r1 += abs(err) <= 0.03
        r3 &= share > p["x3h_backbone_share"]
    r2 &= len(dom) == 1
    accs = {}
    for v in ("fp4_implicit", "int8_best"):
        f = HERE / "acc" / c / v / "accuracy.json"
        if f.exists():
            a16, a32 = acc(f), acc(fp32_ref(c, v))
            accs[v] = {"fp16_encoder_head": a16, "fp32": a32, "delta": a16 - a32}
            acc_ok &= abs(a16 - a32) <= 0.3
    out["configs"][c] = {"cells": cells, "dominant_stages": sorted(dom), "accuracy": accs,
                         "migration_factor_fp32_production": migration({k: pc["step1_fp32"][k] for k in STAGES})}
out.update(R1_cells_within_3pct=r1, R1_holds=r1 >= 14, R2_holds=r2, R3_holds=r3, accuracy_within_0p3=acc_ok)
(HERE / "a3_results.json").write_text(json.dumps(out, indent=1) + "\n")
for c, v in out["configs"].items():
    print(c, {k: (round(x["error"] * 100, 2), x["dominant"], round(x["backbone_share"], 3)) for k, x in v["cells"].items()},
          "mig fp32", round(v["migration_factor_fp32_production"], 2), v["accuracy"])
print({k: out[k] for k in ("R1_cells_within_3pct", "R1_holds", "R2_holds", "R3_holds", "accuracy_within_0p3")})
