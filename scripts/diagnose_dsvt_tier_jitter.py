"""Measure DSVT encoder determinism and order-free native repeat variation per lowered tier (W5, 2026-10-30).

Uses the frozen activation ranges of the (blocked) W5 setup. For each tier and the first two frozen
training frames: max encoder (VFE) feature change between two identical runs, then 20 untouched native
repeats compared order-free with the first run (box/score change; repeats whose detection membership
changed are counted separately). Diagnostic only; no ceiling changed.
"""
import json
from pathlib import Path
import torch
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.matrix_lowering import load_packed_fp4
from src.pipeline.lowered_family import lowered_wrapper
from src.pipeline.order_free_harness import OrderFreeStageHarness, aligned
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
setup=json.load(open("experiments/phase_a_setup/2026-10-30-dsvt-lowered-family/setup.json"))
spec=next(s for s in CONFIGURATIONS if s["id"]=="dsvt_kitti"); ext=load_packed_fp4(setup["extension_cache"])
for tier in ("fp16","fp8","int8","fp4"):
    w=lowered_wrapper(spec,tier,Path("data/kitti"),ext if tier=="fp4" else None,None,setup["activation_amax"].get(tier))
    h=OrderFreeStageHarness(w,"dsvt","x")
    with torch.inference_mode():
        for f in setup["calibration_ids"][:2]:
            raw=h.load_frame(f)
            # Encoder determinism: identical preprocessed batch, two VFE runs.
            b=h.preprocess(raw); e1=w.model.vfe(dict(b))["voxel_features"].clone(); e2=w.model.vfe(dict(h.preprocess(raw)))["voxel_features"].clone()
            enc=float((e1-e2).abs().max()) if e1.shape==e2.shape else float("nan")
            base=w.run(raw)[0]; mb=ms=0.; bad=0
            for _ in range(20):
                try: r=aligned(w.run(raw)[0],base)
                except AssertionError: bad+=1; continue
                if r["pred_boxes"].numel(): mb=max(mb,float((r["pred_boxes"]-base["pred_boxes"]).abs().max())); ms=max(ms,float((r["pred_scores"]-base["pred_scores"]).abs().max()))
            print(tier,f,"encoder max|Δ|",enc,"| 20 repeats: box",round(mb,5),"score",round(ms,5),"membership changes",bad,"| dets",len(base["pred_scores"]))
    del w,h; torch.cuda.empty_cache()
