"""A3 step 2 (STATUS 2026-12-04, pre-registered): predict frame time and stage shares with FP16 encoder and head, from
step 1 (s1-fp32, s1-fp16: production_fp16, 10 frames from sweep frame 100, every stage ablation) and X3h day A (the
first 30 frames, 3 sessions pooled). Stage time = full - ablation of that stage. Same encoder/head saving for every
variant (the backbone precision does not touch them). Writes a3_prediction.json; CPU only.
  python experiments/phase_b/2026-12-03-iiswc/a3-fp16/a3_predict.py"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
X3H = HERE.parent / "a4-headless"
CONFIGS = ["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"]
VARIANTS = ["production_fp16", "fp16_best", "int8_best", "fp4_implicit"]
FRAMES = 30


def stages(summary, config, v="production_fp16"):
    c = summary[config]["condition_ms"][v]
    return {"preprocess": c["full"] - c["ablation_preprocess"], "encode": c["full"] - c["ablation_encode"],
            "backbone": c["full"] - c["ablation"], "head_nms": c["full"] - c["ablation_head_nms"], "frame": c["full"]}


def x3h(config):
    full, back = {v: [] for v in VARIANTS}, {v: [] for v in VARIANTS}
    for n in (1, 2, 3):
        rows = list(csv.DictReader((X3H / f"x3h-dayA-s{n}" / f"{config}.csv").open()))
        order = list(dict.fromkeys(r["frame_id"] for r in rows))[:FRAMES]
        get = {(r["frame_id"], r["variant"], r["measurement"]): float(r["wall_median_ms"]) for r in rows}
        for v in VARIANTS:
            full[v] += [get[(f, v, "full")] for f in order]
            back[v] += [get[(f, v, "full")] - get[(f, v, "ablation")] for f in order]
    return {v: float(np.mean(full[v])) for v in VARIANTS}, {v: float(np.mean(back[v])) for v in VARIANTS}, order


def main():
    s32 = json.loads((HERE / "s1-fp32" / "summary.json").read_text())
    s16 = json.loads((HERE / "s1-fp16" / "summary.json").read_text())
    out = {"inputs": {p: hashlib.sha256((HERE / p / "summary.json").read_bytes()).hexdigest() for p in ("s1-fp32", "s1-fp16")},
           "frames": FRAMES, "configs": {}}
    for config in CONFIGS:
        a, b = stages(s32, config), stages(s16, config)
        d_enc, d_head = a["encode"] - b["encode"], a["head_nms"] - b["head_nms"]
        frame, bb, order = x3h(config)
        cells = {}
        for v in VARIANTS:
            st = {"preprocess": b["preprocess"], "encode": b["encode"], "backbone": bb[v], "head_nms": b["head_nms"]}
            pred = frame[v] - d_enc - d_head
            cells[v] = {"x3h_frame_ms": frame[v], "x3h_backbone_share": bb[v] / frame[v], "predicted_frame_ms": pred,
                        "predicted_stage_ms": st, "predicted_backbone_share": bb[v] / pred,
                        "predicted_dominant": max(st, key=st.get)}
        out["configs"][config] = {"step1_fp32": a, "step1_fp16": b, "encode_saving_ms": d_enc, "head_saving_ms": d_head,
                                  "x3h_frames": order, "cells": cells}
        print(config, f"saving enc {d_enc:.3f} head {d_head:.3f} ms", {v: round(c["predicted_frame_ms"], 3) for v, c in cells.items()},
              {v: c["predicted_dominant"] for v, c in cells.items()})
    (HERE / "a3_prediction.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
