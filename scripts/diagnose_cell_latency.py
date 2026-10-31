"""Diagnostic only (W6, 2026-10-31): forward median (10 warmups, 50 runs, cudaEvent) on one frozen training
frame for every registered cell and each lowered matched FP16. Not a study measurement."""
import json, torch
from pathlib import Path
from src.pipeline.fixed_order_dsvt import study_harness_from_spec, install
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.lowered_family import lowered_family_from_setup
from src.pipeline.order_free_harness import OrderFreeStageHarness
inv=json.load(open("experiments/phase_a_setup/2026-10-31-dsvt-fixed-order-registration/inventory.json"))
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
        entry=next(e for e in inv["configs"] if e["id"]==spec["id"]); setups=set()
        for tier,ev in entry["precision"].items():
            h=study_harness_from_spec(spec,tier,Path("data/kitti").resolve(),ev); h.remove_diagnostics(); raw=frame(h,spec)
            print(spec["id"],tier,h.backend,timed(lambda: h.wrapper.run(raw)),flush=True)
            fam=ev.get("family")
            if fam and "lowered" in h.backend:
                setups.add(json.load(open(fam["path"]))["evidence"]["setup"]["path"])
            del h; torch.cuda.empty_cache()
        for s in setups:
            if spec["pipeline"]=="dsvt": install()
            w=lowered_family_from_setup(s,"fp16"); h=OrderFreeStageHarness(w,spec["pipeline"],"x"); raw=frame(h,spec)
            print(spec["id"],"fp16 (lowered matched)","lowered",timed(lambda: w.run(raw)),flush=True); del w,h; torch.cuda.empty_cache()
