"""Measure DSVT native repeat jitter with order-free pairing (2026-10-30; no ceiling changed).

For the registered DSVT FP16 and BF16 cells, run 20 untouched native repeats on each of the first
two frozen training frames and report the order-free maximum box and score change against the
first run, next to the fixed setup ceilings (5 mm boxes, 0.002 scores).
"""
import json
from pathlib import Path
import torch
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_kitti_backends import lowered_kitti_harness_from_spec
from src.pipeline.order_free_harness import aligned
inv=json.load(open("experiments/phase_a_setup/2026-10-30-second-registration/inventory.json"))
spec=next(s for s in CONFIGURATIONS if s["id"]=="dsvt_kitti"); entry=next(e for e in inv["configs"] if e["id"]=="dsvt_kitti")
ids=json.load(open("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))["roles"]["calibration"][:2]
for tier in ("fp16","bf16"):
    h=lowered_kitti_harness_from_spec(spec,tier,Path("data/kitti").resolve(),entry["precision"][tier]); h.remove_diagnostics()
    with torch.inference_mode():
        for f in ids:
            raw=h.load_frame(f); base=h.wrapper.run(raw)[0]; mb=ms=0.; worst=None
            for _ in range(20):
                r=aligned(h.wrapper.run(raw)[0],base)
                b=float((r["pred_boxes"]-base["pred_boxes"]).abs().max()); d=(r["pred_scores"]-base["pred_scores"]).abs(); s=float(d.max())
                mb=max(mb,b)
                if s>ms: ms=s; i=int(d.argmax()); worst=(round(float(base["pred_scores"][i]),5),round(float(r["pred_scores"][i]),5))
            print(tier,f,"20 repeats order-free max box",round(mb,5),"max score",round(ms,5),"worst score pair",worst)
    del h; torch.cuda.empty_cache()
