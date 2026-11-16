"""FP4 break-even characterization (Phase B extension, headline approved 2026-11-16).

Claim under test: on the RTX 5080 there is a GEMM row count M below which NVFP4 activation packing plus the
FP4 GEMM is slower than the lowered FP16 GEMM (FP16*, decision D1), and the LiDAR backbone GEMMs sit below it.

  shapes --config C   one FP4 harness, records every packed-GEMM (M, N, K) over a few sweep frames
  sweep               microbenchmark: per (N, K) seen and an M grid, time FP16* torch.mm, FP4 pack, FP4 GEMM,
                      pack+GEMM; also the measured DRAM copy bandwidth, so packing can be placed against the
                      bandwidth floor of the bytes it must move (is the overhead fundamental or the packer?)

Timing as Phase B: cudaEvent + wall, 10 warmups, 100 repeats, median + p95, one pinned core, TF32 off.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import time
import torch
from scripts.run_phase0 import measure
from src.pipeline.pilot_results import percentile

INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")
KITTI_MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
E2M1_MAX, E4M3_MAX = 6.0, 448.0


def setup(core):
    if "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("BMQ is committed to one RTX 5080")
    os.sched_setaffinity(0, {core})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def shapes(args):
    from src.pipeline.active_dispatch import study_harness_from_spec
    from src.pipeline.configurations import CONFIGURATIONS
    inventory = json.loads(INVENTORY.read_text())
    spec = next(s for s in CONFIGURATIONS if s["id"] == args.config)
    entry = next(e for e in inventory["configs"] if e["id"] == args.config)
    evidence = entry["precision"]["fp4"]
    if spec["dataset"] == "nuscenes":
        root, ids = Path(inventory["nuscenes"]["root"]), json.loads(Path(inventory["nuscenes"]["source"]).read_text())["roles"]["sweep"]
    else:
        root, ids = Path("data/kitti"), json.loads(KITTI_MANIFEST.read_text())["roles"]["sweep"]
    calls, active = [], {"on": False}
    with torch.inference_mode():
        harness = study_harness_from_spec(spec, "fp4", root.resolve(), evidence)
        patched = [m for name, m in sys.modules.items() if name.startswith("bmq_nvfp4_packed") and hasattr(m, "gemm")]
        if not patched:
            raise RuntimeError("No packed FP4 extension loaded; this config does not use the packed path")
        for module in patched:
            original = module.gemm
            def recorder(a, sa, b, sb, m, n, k, alpha, _original=original):
                if active["on"]:
                    calls.append((int(m), int(n), int(k)))
                return _original(a, sa, b, sb, m, n, k, alpha)
            module.gemm = recorder
        per_frame = []
        for frame in ids[:args.frames]:
            raw = harness.load_frame(frame)
            calls.clear(); active["on"] = True
            harness.check_frame(raw)
            active["on"] = False
            per_frame.append({"frame_id": frame, "calls": list(calls)})
    record = {"kind": "fp4_gemm_shapes", "configuration": args.config, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "frames": per_frame, "modules_patched": len(patched),
              "note": "check_frame runs the native forward and its checks, so a GEMM may appear more than once per frame"}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.config, len(per_frame[0]["calls"]), "calls on frame 0;", len(set(per_frame[0]["calls"])), "distinct")


def timed(function, deadline):
    wall, cuda = measure(function, 10, 100, deadline)
    return {"cuda_median_ms": statistics.median(cuda), "cuda_p95_ms": percentile(cuda, .95),
            "wall_median_ms": statistics.median(wall)}


def sweep(args):
    from src.pipeline.fast_lowering import load_cached_fp4
    ext = load_cached_fp4()
    deadline = time.monotonic() + 4 * 3600
    seen = Counter()
    for path in args.shapes:
        record = json.loads(Path(path).read_text())
        for frame in record["frames"]:
            seen.update((record["configuration"], m, n, k) for m, n, k in frame["calls"])
    nk = sorted({(n, k) for _, _, n, k in seen})
    observed = sorted({(m, n, k) for _, m, n, k in seen})
    grid = [(m, n, k) for n, k in nk for m in (2 ** e for e in range(8, 22)) if m * k <= args.max_elements]
    points = sorted(set(observed) | set(grid))
    held_out = set()
    if args.points:  # pre-declared confirmation run: observed LiDAR shapes plus the held-out points only
        held_out = {tuple(p) for p in json.loads(args.points.read_text())["held_out"]}
        points = sorted(set(observed) | held_out)
    gen = torch.Generator(device="cuda").manual_seed(7331)
    big = torch.empty(args.max_elements, device="cuda")
    copy_out = torch.empty_like(big)
    bandwidth = timed(lambda: copy_out.copy_(big), deadline)  # read + write of 4 B/elem
    copy_gbs = 2 * 4 * args.max_elements / (bandwidth["cuda_median_ms"] * 1e6)
    del big, copy_out
    rows = []
    with torch.inference_mode():
        for index, (m, n, k) in enumerate(points):
            a = torch.randn(m, k, device="cuda", generator=gen)
            w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
            a_global = float(a.abs().max()) / (E2M1_MAX * E4M3_MAX)
            w_global = float(w.abs().max()) / (E2M1_MAX * E4M3_MAX)
            pw, sw, _ = ext.pack(w, m, n, False, w_global, False)
            pa, sa, _ = ext.pack(a, m, n, True, a_global, False)
            a16, w16 = a.half(), w.t().contiguous().half()
            alpha = a_global * w_global
            result = {"m": m, "n": n, "k": k, "observed": (m, n, k) in observed, "held_out": (m, n, k) in held_out,
                      "configs": sorted({c for c, *s in seen if tuple(s) == (m, n, k)}),
                      "fp16_mm": timed(lambda: torch.mm(a16, w16), deadline),
                      "fp4_pack": timed(lambda: ext.pack(a, m, n, True, a_global, False), deadline),
                      "fp4_gemm": timed(lambda: ext.gemm(pa, sa, pw, sw, m, n, k, alpha), deadline),
                      "fp4_pack_gemm": timed(lambda: ext.gemm(*ext.pack(a, m, n, True, a_global, False)[:2],
                                                              pw, sw, m, n, k, alpha), deadline)}
            # Minimum bytes the packer must move: FP32 read, E2M1 write, one E4M3 scale per 16 values.
            pack_bytes = m * k * 4 + m * k // 2 + m * k // 16
            result["pack_bandwidth_floor_ms"] = pack_bytes / (copy_gbs * 1e6)
            result["speedup_pack_gemm_vs_fp16"] = result["fp16_mm"]["cuda_median_ms"] / result["fp4_pack_gemm"]["cuda_median_ms"]
            result["speedup_gemm_only_vs_fp16"] = result["fp16_mm"]["cuda_median_ms"] / result["fp4_gemm"]["cuda_median_ms"]
            rows.append(result)
            del a, w, pw, sw, pa, sa, a16, w16
            print(f"[{index + 1}/{len(points)}] M={m} N={n} K={k} pack+gemm {result['speedup_pack_gemm_vs_fp16']:.2f}x "
                  f"gemm-only {result['speedup_gemm_only_vs_fp16']:.2f}x pack/floor "
                  f"{result['fp4_pack']['cuda_median_ms'] / result['pack_bandwidth_floor_ms']:.1f}", flush=True)
    record = {"kind": "fp4_breakeven_sweep", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "gpu": torch.cuda.get_device_name(), "copy_bandwidth_gbs": copy_gbs, "copy_timing": bandwidth,
              "shape_sources": [str(p) for p in args.shapes], "warmup": 10, "repeats": 100,
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "rows": rows}
    args.output.write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("shapes")
    s.add_argument("--config", required=True, choices=["pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti"])
    s.add_argument("--frames", type=int, default=5)
    w = sub.add_parser("sweep")
    w.add_argument("--shapes", nargs="+", required=True)
    w.add_argument("--points", type=Path, help="prediction.json; sweep its held_out points instead of the M grid")
    w.add_argument("--max-elements", type=int, default=2 ** 28)
    for p in (s, w):
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--core", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    setup(args.core)
    shapes(args) if args.mode == "shapes" else sweep(args)


if __name__ == "__main__":
    main()
