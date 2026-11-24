"""Diagnostic (registered 2026-11-24): why production FP16 DSVT takes 27.30 ms per frame on the 100 sweep frames
(implicit-conv measure, 2026-11-22) but 22.69 ms on the first 100 controller_test frames at the same OpenPCDet default
NMS setting (transfer traces, 2026-11-19). One session, the two frame sets interleaved frame by frame, production FP16,
default NMS, full frame, 10 warmups then the median of 100 calls, core 2. Descriptive. bmq:sparse-int8, GPU.
  python experiments/phase_b/2026-11-22-implicit-conv/dsvt_frames.py > experiments/phase_b/2026-11-22-implicit-conv/dsvt_frames.txt"""
import json
import os
import statistics
import time
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.run_phase0 import measure
from src.pipeline.active_dispatch import study_harness_from_spec

os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
spec, entry, root, fp4, sweep = fe.setup("dsvt_kitti")
del fp4; torch.cuda.empty_cache()
test = json.loads(fe.KITTI.read_text())["roles"]["controller_test"][:100]
h = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
deadline, ms, pts = time.monotonic() + 3600, {"sweep": [], "controller_test": []}, {"sweep": [], "controller_test": []}
with torch.inference_mode():
    for i, pair in enumerate(zip(sweep[:100], test)):
        for name, frame in zip(("sweep", "controller_test"), pair):
            raw = h.load_frame(frame); cached, hb, _ = h.check_frame(raw)
            if i == 0 and name == "sweep":
                h.remove_diagnostics()
            wall, _ = measure(h.condition(raw, "full", "full", cached, hb), 10, 100, deadline)
            ms[name].append(statistics.median(wall)); pts[name].append(int(raw["points"].shape[0]))
for name in ms:
    print(name, json.dumps({"frames": len(ms[name]), "mean_ms": round(float(np.mean(ms[name])), 2),
                            "mean_points": round(float(np.mean(pts[name]))), "overlap": len(set(sweep[:100]) & set(test))}))
print("correlation(points, ms) over both sets", round(float(np.corrcoef(pts["sweep"] + pts["controller_test"],
                                                                         ms["sweep"] + ms["controller_test"])[0, 1]), 3))
