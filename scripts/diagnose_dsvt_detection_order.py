"""Diagnose DSVT native repeat differences as detection-order swaps (2026-10-30; no tolerance changed).

Runs the registered DSVT FP16 cell ten times on one frozen training frame and, for the first
repeat whose order-sensitive box difference exceeds the 5 mm stability ceiling, reports the
swapped rows, their scores and the order-free (nearest-centre) box difference.
"""
import json
from pathlib import Path
import torch
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_kitti_backends import lowered_kitti_harness_from_spec
inv=json.load(open("experiments/phase_a_setup/2026-10-30-second-registration/inventory.json"))
spec=next(s for s in CONFIGURATIONS if s["id"]=="dsvt_kitti")
entry=next(e for e in inv["configs"] if e["id"]=="dsvt_kitti")
h=lowered_kitti_harness_from_spec(spec,"fp16",Path("data/kitti").resolve(),entry["precision"]["fp16"]); h.remove_diagnostics()
with torch.inference_mode():
    raw=h.load_frame("000095"); base=h.wrapper.run(raw)[0]
    for k in range(10):
        r=h.wrapper.run(raw)[0]
        d=(r["pred_boxes"]-base["pred_boxes"]).abs().max(1).values
        if float(d.max())>0.005:
            i=[int(x) for x in (d>0.005).nonzero().flatten()]
            # Order-free: nearest base box for each run box.
            dist=torch.cdist(r["pred_boxes"][:,:3],base["pred_boxes"][:,:3]); j=dist.argmin(1)
            matched=float((r["pred_boxes"]-base["pred_boxes"][j]).abs().max())
            print("repeat",k,"differing rows",i,"scores run",[round(float(r["pred_scores"][x]),5) for x in i],
                  "scores base",[round(float(base["pred_scores"][x]),5) for x in i],"order-free max box diff",round(matched,5),"perm",sorted(j.tolist())==list(range(len(j))))
            break
    else: print("no large diff in 10 repeats")
