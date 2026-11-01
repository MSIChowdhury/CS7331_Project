"""Diagnostic only (W6, 2026-10-31): forward median (10 warmups, 50 runs, cudaEvent) on one frozen training
frame for every registered cell and each lowered matched FP16. Not a study measurement."""
import json, sys, torch
from pathlib import Path
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS
inv=json.load(open(sys.argv[1] if len(sys.argv) > 1 else "experiments/phase_a_setup/2026-10-31-dsvt-fixed-order-registration/inventory.json"))
kitti=json.load(open("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))["roles"]["calibration"][0]
def timed(fn):
    for _ in range(10): fn()
    t=[]
    for _ in range(50):
        s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record(); fn(); e.record(); torch.cuda.synchronize(); t.append(s.elapsed_time(e))
    return round(sorted(t)[25],1)
def frame(h,spec):
    return h.wrapper.load_calibration_frame(inv["nuscenes"]["calibration_ids"][0]) if spec["dataset"]=="nuscenes" else h.load_frame(kitti)
with torch.inference_mode():
    for spec in CONFIGURATIONS:
        entry=next(e for e in inv["configs"] if e["id"]==spec["id"])
        jobs=[(tier,ev,tier) for tier,ev in entry["precision"].items()]
        jobs+=[("fp16",baseline_evidence(b),"fp16 (matched for "+"/".join(b["for"])+")") for b in matched_baselines(entry)]
        for tier,ev,label in jobs:
            h=study_harness_from_spec(spec,tier,Path("data/kitti").resolve(),ev); h.remove_diagnostics(); raw=frame(h,spec)
            print(spec["id"],label,h.backend,timed(lambda: h.wrapper.run(raw)),flush=True)
            del h; torch.cuda.empty_cache()
