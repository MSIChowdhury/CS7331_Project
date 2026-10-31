"""Feasibility of a deterministic DSVT production path (W5 option 1, 2026-10-31). Diagnostic only.

Upstream DynamicVoxelVFE averages points per voxel with torch_scatter.scatter_mean (float atomics;
summation order varies between runs). Candidate: identical math, summed per voxel in a fixed order
(stable sort by voxel, torch.segment_reduce). Modes: upstream; deterministic VFE; deterministic VFE plus
torch.use_deterministic_algorithms (covers the duplicate-index set-to-voxel scatter_ in the backbone).
Per tier and frozen training frame: bitwise repeat equality of encoder, 3D backbone and detections over
20 repeats, and order-free max change. Then FP16-tier VFE and full-forward latency per mode.
"""
import os
import sys
import torch
from pathlib import Path
import json

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe as dvfe
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.matrix_lowering import load_packed_fp4
from src.pipeline.lowered_family import lowered_wrapper
from src.pipeline.order_free_harness import OrderFreeStageHarness, aligned

UPSTREAM = dvfe.torch_scatter


class FixedOrderScatter:
    @staticmethod
    def scatter_mean(src, index, dim=0):
        assert dim == 0 and index.dim() == 1
        counts = torch.bincount(index)
        sums = torch.segment_reduce(src[torch.argsort(index, stable=True)], "sum", lengths=counts, axis=0)
        return sums / counts.clamp_min(1).unsqueeze(1).to(src.dtype)

    scatter_max = staticmethod(UPSTREAM.scatter_max)


def mode(name):
    dvfe.torch_scatter = UPSTREAM if name == "upstream" else FixedOrderScatter
    torch.use_deterministic_algorithms(name == "fixed_vfe+deterministic_flag", warn_only=True)


def candidate_accuracy():
    """Fixed-order mean against an FP64 reference and upstream on one real frame."""
    torch.manual_seed(0)
    index = torch.randint(0, 20000, (120000,), device="cuda").unique(return_inverse=True)[1]
    src = torch.randn(120000, 3, device="cuda") * 40
    exact = UPSTREAM.scatter_mean(src.double(), index, dim=0)
    a, b = FixedOrderScatter.scatter_mean(src, index), FixedOrderScatter.scatter_mean(src, index)
    print("candidate bitwise repeat", torch.equal(a, b), "| max|Δ| vs FP64", float((a - exact).abs().max()),
          "| upstream max|Δ| vs FP64", float((UPSTREAM.scatter_mean(src, index, dim=0) - exact).abs().max()), flush=True)


def repeat(tier, setup, spec, ext, name, frames, repeats=20):
    mode(name)
    w = lowered_wrapper(spec, tier, Path("data/kitti"), ext if tier == "fp4" else None, None,
                        setup["activation_amax"].get(tier))
    h = OrderFreeStageHarness(w, "dsvt", "x")
    seen = {}
    hooks = [w.model.vfe.register_forward_hook(lambda m, i, o: seen.__setitem__("vfe", o["voxel_features"].clone())),
             w.model.backbone_3d.register_forward_hook(lambda m, i, o: seen.__setitem__("b3d", o["pillar_features"].clone()))]
    with torch.inference_mode():
        for f in frames:
            raw = h.load_frame(f)
            base = w.run(raw)[0]; ref = dict(seen)
            same = {"vfe": 0, "b3d": 0, "dets": 0}; mb = ms = 0.; membership = 0
            for _ in range(repeats):
                out = w.run(raw)[0]
                for k in ("vfe", "b3d"):
                    same[k] += seen[k].shape == ref[k].shape and torch.equal(seen[k], ref[k])
                same["dets"] += all(torch.equal(out[k], base[k]) for k in base)
                try:
                    r = aligned(out, base)
                except AssertionError:
                    membership += 1; continue
                if r["pred_boxes"].numel():
                    mb = max(mb, float((r["pred_boxes"] - base["pred_boxes"]).abs().max()))
                    ms = max(ms, float((r["pred_scores"] - base["pred_scores"]).abs().max()))
            print(name, tier, f, "bitwise-equal repeats vfe/b3d/dets",
                  f"{same['vfe']}/{same['b3d']}/{same['dets']} of {repeats}",
                  "| order-free box", round(mb, 5), "score", round(ms, 5), "membership changes", membership,
                  "| dets", len(base["pred_scores"]), flush=True)
    for hook in hooks:
        hook.remove()
    del w, h; torch.cuda.empty_cache()


def latency(setup, spec, frames):
    def timed(fn, warmup=10, measure=100):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(measure):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize(); times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2], times[int(.95 * len(times)) - 1]
    for name in ("upstream", "fixed_vfe", "fixed_vfe+deterministic_flag"):
        mode(name)
        w = lowered_wrapper(spec, "fp16", Path("data/kitti"), None, None, setup["activation_amax"].get("fp16"))
        h = OrderFreeStageHarness(w, "dsvt", "x")
        with torch.inference_mode():
            for f in frames:
                raw = h.load_frame(f); batch = h.preprocess(raw)
                vfe = timed(lambda: w.model.vfe(dict(batch)))
                full = timed(lambda: w.run(raw))
                print("latency", name, f, "vfe median/p95 ms", [round(t, 4) for t in vfe],
                      "| full forward median/p95 ms", [round(t, 3) for t in full], flush=True)
        del w, h; torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    setup = json.load(open("experiments/phase_a_setup/2026-10-30-dsvt-lowered-family/setup.json"))
    spec = next(s for s in CONFIGURATIONS if s["id"] == "dsvt_kitti")
    ext = load_packed_fp4(setup["extension_cache"]); frames = setup["calibration_ids"][:2]
    candidate_accuracy()
    for tier in ("fp16", "fp8", "int8", "fp4"):
        for name in ("upstream", "fixed_vfe", "fixed_vfe+deterministic_flag"):
            repeat(tier, setup, spec, ext, name, frames)
    if "--no-latency" not in sys.argv:
        latency(setup, spec, frames)
