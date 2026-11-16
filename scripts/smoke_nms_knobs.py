"""Diagnostic only (Phase C setup): on a few calibration frames, check that CPU NMS returns exactly what
OpenPCDet's GPU NMS returns at each score threshold, and roughly time post-processing for each of the six
(placement, threshold) settings plus the OpenPCDet default. 5 warmups, 20 runs, cudaEvent median.
Not a study measurement; writes one JSON."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.nms_control import configure

SETTINGS = [(p, t) for p in ("gpu", "cpu") for t in (0.3, 0.5, 0.7)] + [("gpu", 0.1)]


def timed(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(); end.record(); torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--tiers", nargs="+", default=["fp16", "fp4"])
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory = json.loads(args.inventory.read_text())
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    entry = next(e for e in inventory["configs"] if e["id"] == "pointpillars_kitti")
    frames = json.loads(args.manifest.read_text())["roles"]["calibration"][:args.frames]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    result = {"kind": "diagnostic_nms_knob_smoke", "frames": frames, "cells": {}}
    with torch.inference_mode():
        for tier in args.tiers:
            harness = study_harness_from_spec(spec, tier, Path("data/kitti").resolve(), entry["precision"][tier])
            model, rows = harness.model, []
            for index, frame in enumerate(frames):
                raw = harness.load_frame(frame)
                _, head_batch, _ = harness.check_frame(raw)
                if index == 0:
                    harness.remove_diagnostics()
                row, outputs = {"frame": frame}, {}
                for placement, threshold in SETTINGS:
                    configure(model, placement, threshold)
                    out = model.post_processing(dict(head_batch))[0][0]
                    outputs[(placement, threshold)] = out
                    row[f"{placement}@{threshold}"] = {"detections": int(out["pred_boxes"].shape[0]),
                        "ms": timed(lambda: model.post_processing(dict(head_batch))[0])}
                for threshold in (0.3, 0.5, 0.7):
                    g, c = outputs[("gpu", threshold)], outputs[("cpu", threshold)]
                    row[f"identical@{threshold}"] = all(torch.equal(g[k], c[k]) for k in ("pred_boxes", "pred_scores", "pred_labels"))
                rows.append(row)
            configure(model, "gpu", 0.1)
            summary = {key: {"mean_detections": statistics.mean(r[key]["detections"] for r in rows),
                             "mean_ms": statistics.mean(r[key]["ms"] for r in rows)}
                       for key in rows[0] if "@" in key and not key.startswith("identical")}
            summary["cpu_equals_gpu_all_frames"] = all(r[f"identical@{t}"] for r in rows for t in (0.3, 0.5, 0.7))
            result["cells"][tier] = {"summary": summary, "per_frame": rows}
            print(tier, json.dumps(summary), flush=True)
            del harness; torch.cuda.empty_cache()
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
