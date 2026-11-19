import collections, torch
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
calls = collections.Counter(); orig = fu.fused_gemm
def counting(op, *a):
    calls[a[2][0]] += 1; return orig(op, *a)
fu.fused_gemm = counting
with torch.inference_mode():
    for config in fe.CONFIGS:
        calls.clear()
        _, _, _, h, frames = fe.setup(config)
        fu.use_fused(True); d = fe.detections(h, h.load_frame(frames[0])); fu.use_fused(False)
        print(config, "fused calls by mode (0 dense,1 conv,2 deconv,3 sparse):", dict(calls), "boxes:", len(d["pred_boxes"]), flush=True)
        del h; torch.cuda.empty_cache()
