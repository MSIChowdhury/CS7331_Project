"""End-to-end fused FP4 (2026-11-19, step 1 of the strengthening plan; claims in STATUS.md before measuring).

FP4 operands are built either the current way (FP32 operand, then a separate NVFP4 packing pass) or by
quantize-on-gather (src/pipeline/native/nvfp4_gather.cu: im2col / sparse gather / dense rows packed in one pass,
byte-identical values and scales). Same harnesses, frames and instruments as Phase B: study_harness_from_spec,
full frame and backbone-ablated frame (backbone = full - ablated, as Phase B), cudaEvent/wall timing (10 warmups,
100 repeats, median), condition order shuffled per frame.
  python -m scripts.fused_e2e check --output DIR [--frames 5]
  python -m scripts.fused_e2e measure --output DIR [--frames 50] [--seed 7331]
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import torch
from scripts.run_active_study import baseline_evidence, matched_baselines
from scripts.run_phase0 import measure
from src.pipeline import fused_lowering
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS

INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")
KITTI = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")


def setup(config):
    spec = next(s for s in CONFIGURATIONS if s["id"] == config)
    entry = next(e for e in json.loads(INVENTORY.read_text())["configs"] if e["id"] == config)
    root = Path("data/kitti").resolve()
    fp4 = study_harness_from_spec(spec, "fp4", root, entry["precision"]["fp4"])
    if spec["dataset"] == "nuscenes":
        frames = json.loads(Path(entry["precision"]["fp4"]["data_manifest"]).read_text())["roles"]["sweep"]
    else:
        frames = json.loads(KITTI.read_text())["roles"]["sweep"]
    return spec, entry, root, fp4, frames


def detections(harness, raw):
    out = harness.run(raw)
    torch.cuda.synchronize()
    out = out[0] if isinstance(out, (list, tuple)) else out
    found = {k: v.clone() for k, v in out.items() if torch.is_tensor(v)}
    assert {"pred_boxes", "pred_scores", "pred_labels"} <= found.keys(), sorted(found)
    return found


def check(args):
    """Detections with quantize-on-gather must be bitwise identical to the unfused FP4 path."""
    report = {}
    with torch.inference_mode():
        for config in CONFIGS:
            _, _, _, harness, frames = setup(config)
            same = []
            for frame in frames[:args.frames]:
                raw = harness.load_frame(frame)
                fused_lowering.use_fused(False); a = detections(harness, raw)
                fused_lowering.use_fused(True, args.fast); b = detections(harness, raw)
                same.append(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a))
            fused_lowering.use_fused(False)
            harness.remove_diagnostics()
            report[config] = {"frames": args.frames, "packer": "f2" if args.fast else "f1", "bitwise_identical": same}
            print(f"{config}: {sum(same)}/{len(same)} frames bitwise identical", flush=True)
            del harness
            torch.cuda.empty_cache()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "check.json").write_text(json.dumps(report, indent=2) + "\n")


def run_measure(args):
    os.sched_setaffinity(0, {2})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rng = random.Random(args.seed)
    deadline = __import__("time").monotonic() + 3.9 * 3600
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode():
        for config in CONFIGS:
            spec, entry, root, fp4, frames = setup(config)
            matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
            fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
            variants = {"fp16_matched": (fp16, False, False), "fp4_unfused": (fp4, False, False),
                        "fp4_fused": (fp4, True, False)}
            if args.fast:  # F2: the faster packer as a fourth variant, same frames and shuffled order
                variants["fp4_fused_fast"] = (fp4, True, True)
            for frame in frames[:args.frames]:
                prepared = {}
                for name, (harness, on, fast) in variants.items():
                    fused_lowering.use_fused(on, fast)
                    raw = harness.load_frame(frame)
                    cached, head_batch, _ = harness.check_frame(raw)
                    prepared[name] = {kind: harness.condition(raw, kind, stage, cached, head_batch)
                                      for kind, stage in (("full", "full"), ("ablation", "backbone"))}
                order = [(name, kind) for name in variants for kind in ("full", "ablation")]
                rng.shuffle(order)
                for name, kind in order:
                    fused_lowering.use_fused(*variants[name][1:])
                    wall, cuda = measure(prepared[name][kind], 10, 100, deadline)
                    rows.append({"config": config, "frame_id": frame, "variant": name, "measurement": kind,
                                 "wall_median_ms": statistics.median(wall), "cuda_median_ms": statistics.median(cuda)})
                done = [r for r in rows if r["config"] == config]
                print(f"{config} frame {len(done) // (2 * len(variants))}/{args.frames}", flush=True)
            fused_lowering.use_fused(False)
            for harness in (fp4, fp16):
                harness.remove_diagnostics()
            del fp4, fp16, variants, prepared
            torch.cuda.empty_cache()
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output / "run.json").write_text(json.dumps({
        "kind": "fused_e2e", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "frames": args.frames,
        "seed": args.seed, "packers": ["f1", "f2"] if args.fast else ["f1"],
        "complete": len(rows) == len(CONFIGS) * args.frames * (8 if args.fast else 6)}, indent=2) + "\n")


def summarize(directory):
    rows = list(csv.DictReader(open(Path(directory) / "results.csv")))
    get = {(r["config"], r["frame_id"], r["variant"], r["measurement"]): float(r["wall_median_ms"]) for r in rows}
    print("Per-frame means (ms), wall median per condition; backbone = full - backbone-ablated frame (Phase B)")
    for config in CONFIGS:
        frames = sorted({f for c, f, _, _ in get if c == config})
        full = lambda v: statistics.mean(get[(config, f, v, "full")] for f in frames)
        bb = lambda v: statistics.mean(get[(config, f, v, "full")] - get[(config, f, v, "ablation")] for f in frames)
        print(f"  {config:22s} backbone FP16* {bb('fp16_matched'):.2f} | unfused FP4 {bb('fp4_unfused'):.2f} "
              f"({bb('fp16_matched') / bb('fp4_unfused'):.2f}x) | fused FP4 {bb('fp4_fused'):.2f} "
              f"({bb('fp16_matched') / bb('fp4_fused'):.2f}x)   frame FP16* {full('fp16_matched'):.2f} | unfused "
              f"{full('fp4_unfused'):.2f} | fused {full('fp4_fused'):.2f}  ({len(frames)} frames)")
        if any(v == "fp4_fused_fast" for c, _, v, _ in get if c == config):
            print(f"  {'':22s} F2 packer: backbone {bb('fp4_fused_fast'):.2f} ({bb('fp16_matched') / bb('fp4_fused_fast'):.2f}x of "
                  f"FP16*) | frame {full('fp4_fused_fast'):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check"); c.add_argument("--output", type=Path, required=True); c.add_argument("--frames", type=int, default=5)
    c.add_argument("--fast", action="store_true")
    m = sub.add_parser("measure"); m.add_argument("--output", type=Path, required=True)
    m.add_argument("--frames", type=int, default=50); m.add_argument("--seed", type=int, default=7331)
    m.add_argument("--fast", action="store_true", help="add the F2 packer as a fourth variant")
    s = sub.add_parser("summary"); s.add_argument("directory", type=Path)
    a = parser.parse_args()
    {"check": check, "measure": run_measure, "summary": lambda a: summarize(a.directory)}[a.command](a)
