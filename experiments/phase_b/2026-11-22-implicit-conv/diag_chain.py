"""Block outputs on 3 real PP KITTI frames: pinned F3 FP4 and implicit FP4 vs the matched FP16* family (relative L2),
and final detections. Locates where the implicit chain departs from the pinned FP4 path.
  python experiments/phase_b/2026-11-22-implicit-conv/diag_chain.py"""
import torch
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline import fused_lowering as fu, implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec

torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
import os, sys
CONFIG = sys.argv[1] if len(sys.argv) > 1 else "pointpillars_kitti"
spec, entry, root, fp4, frames = fe.setup(CONFIG)
from src.pipeline import implicit_equalize as eq
EQ = eq.load_factors(f"experiments/phase_b/2026-11-22-implicit-conv/equalization/{CONFIG}.json") if os.environ.get("EQ") else None
matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))


def capture(h, raw, glue, implicit=False):
    fu.configure(None); ic.remove(fp4.model)
    fu.configure_f3(glue)
    if implicit: ic.install(fp4.model, equalization=EQ)
    outs = {}
    hooks = [b.register_forward_hook(lambda m, a, o, i=i: outs.__setitem__(i, o.detach().float().clone()))
             for i, b in enumerate(h.model.backbone_2d.blocks)]
    det = h.run(raw); torch.cuda.synchronize()
    for k in hooks: k.remove()
    det = det[0] if isinstance(det, (list, tuple)) else det
    return outs, det


rel = lambda a, b: float((a - b).norm() / b.norm())
with torch.inference_mode():
    for frame in frames[:3]:
        raw = fp16.load_frame(frame)
        ref, dref = capture(fp16, raw, "fp16")
        pin, dpin = capture(fp4, fp4.load_frame(frame), "fp4")
        imp, dimp = capture(fp4, fp4.load_frame(frame), "fp4", True)
        print(frame, "blocks pinned vs FP16*", [round(rel(pin[i], ref[i]), 4) for i in ref],
              "implicit vs FP16*", [round(rel(imp[i], ref[i]), 4) for i in ref],
              "means", [(round(float(ref[i].mean()), 4), round(float(pin[i].mean()), 4), round(float(imp[i].mean()), 4)) for i in ref])
        print("   dets FP16*/pinned/implicit", dref["pred_scores"].numel(), dpin["pred_scores"].numel(), dimp["pred_scores"].numel(),
              "top scores", [round(float(d["pred_scores"].max()), 3) if d["pred_scores"].numel() else None for d in (dref, dpin, dimp)])
