"""Diagnostic only (2026-11-01, after the PP KITTI Phase B sweep): why INT8 isolated NMS is ~0.69 ms vs ~0.85 ms.
For each PointPillars KITTI cell and matched FP16, on the first N frozen sweep frames: boxes above SCORE_THRESH
entering NMS (class-agnostic, as configured), final detections, and isolated post_processing median
(10 warmups, 100 runs, cudaEvent). Not a study measurement; writes one JSON."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS


def timed(fn):
    for _ in range(10):
        fn()
    times = []
    for _ in range(100):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(); end.record(); torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def candidates(model, head_batch):
    scores = head_batch["batch_cls_preds"][0]
    if not head_batch.get("cls_preds_normalized", False):
        scores = torch.sigmoid(scores)
    return int((scores.max(dim=-1).values > model.model_cfg.POST_PROCESSING.SCORE_THRESH).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--config", default="pointpillars_kitti")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory = json.loads(args.inventory.read_text())
    spec = next(s for s in CONFIGURATIONS if s["id"] == args.config)
    entry = next(e for e in inventory["configs"] if e["id"] == args.config)
    frames = json.loads(args.manifest.read_text())["roles"]["sweep"][:args.frames]
    jobs = [(tier, evidence, tier) for tier, evidence in entry["precision"].items()]
    jobs += [("fp16", baseline_evidence(b), "fp16-matched-" + "-".join(b["for"])) for b in matched_baselines(entry)]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    result = {"kind": "diagnostic_nms_candidates", "configuration": args.config, "frames": frames, "cells": {}}
    with torch.inference_mode():
        for tier, evidence, label in jobs:
            harness = study_harness_from_spec(spec, tier, Path("data/kitti").resolve(), evidence)
            per_frame = []
            for index, frame in enumerate(frames):
                raw = harness.load_frame(frame)
                _, head_batch, detections = harness.check_frame(raw)
                if index == 0:
                    harness.remove_diagnostics()
                per_frame.append({"frame": frame, "nms_candidates": candidates(harness.model, head_batch),
                                  "detections": detections,
                                  "nms_median_ms": timed(lambda: harness.model.post_processing(dict(head_batch))[0])})
            result["cells"][label] = {
                "mean_nms_candidates": statistics.mean(r["nms_candidates"] for r in per_frame),
                "mean_detections": statistics.mean(r["detections"] for r in per_frame),
                "mean_nms_median_ms": statistics.mean(r["nms_median_ms"] for r in per_frame),
                "per_frame": per_frame}
            print(label, {k: round(v, 3) for k, v in result["cells"][label].items() if k != "per_frame"}, flush=True)
            del harness; torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
