"""B latency (registered 2026-11-22, B0 selection fixed before timing): FP4-selective vs fused FP16* vs fused FP4.
Selective = the matched FP16* family with the one operator B0 selected (selection.json: the (N, K) GEMM predicted to
win) replaced by the FP4 family's operator of the same module name; glue configure("f3", epilogue, fp16_gather) so
FP16 operators get the F3 FP16* glue and the FP4 operator the F3 FP4 glue. Per frame: full and backbone-ablated wall
median of 100 calls after 10 warmups, variant order shuffled (seed 7331), core 2. B1 latency part: selective frame
time below both others (paired 95% bootstrap CI below 0) on PP KITTI, SECOND and DSVT (PP nuScenes selects nothing).
  python experiments/phase_b/2026-11-22-selective-fp4/measure.py --frames 100 --output DIR"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from scripts.run_phase0 import measure as timed
from src.pipeline import fused_lowering as fu
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.matrix_lowering import MatrixOp

GLUE = {"fp16_star": (None, True, True), "fp4": ("f3", True, False), "selective": ("f3", True, True)}


def selected_ops(fp4_model, config):
    picks = [(s["n"], s["k"]) for s in json.loads(Path(__file__).with_name("selection.json").read_text())["shapes"][config]
             if s["fp4"]]
    return {name: op for name, op in fp4_model.named_modules() if isinstance(op, MatrixOp) and (op.n, op.k) in picks}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=100); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--configs", nargs="+", default=["pointpillars_kitti", "second_kitti", "dsvt_kitti"])
    args = p.parse_args()
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    rng, deadline, summary = random.Random(7331), time.monotonic() + 3.9 * 3600, {}
    with torch.inference_mode():
        for config in args.configs:
            spec, entry, root, fp4, frames = fe.setup(config)
            matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
            fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
            selective = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
            ops = selected_ops(fp4.model, config)
            if len(ops) != 1:
                raise ValueError(f"{config}: expected exactly one selected operator, found {sorted(ops)}")
            (name, op), = ops.items()
            parent, attr = name.rsplit(".", 1)
            setattr(selective.model.get_submodule(parent), attr, op)
            harnesses = {"fp16_star": fp16, "fp4": fp4, "selective": selective}
            rows = []
            for i, frame in enumerate(frames[:args.frames]):
                calls = {}
                for v, h in harnesses.items():
                    fu.configure(*GLUE[v])
                    raw = h.load_frame(frame); cached, hb, _ = h.check_frame(raw)
                    calls[v] = {k: h.condition(raw, k, s, cached, hb) for k, s in (("full", "full"), ("ablation", "backbone"))}
                order = [(v, k) for v in calls for k in ("full", "ablation")]
                rng.shuffle(order)
                for v, k in order:
                    fu.configure(*GLUE[v])
                    wall, _ = timed(calls[v][k], 10, 100, deadline)
                    rows.append({"config": config, "frame_id": frame, "variant": v, "measurement": k,
                                 "wall_median_ms": statistics.median(wall)})
                if (i + 1) % 20 == 0:
                    print(f"{config} frame {i + 1}", flush=True)
            fu.configure(None)
            with (args.output / f"{config}.csv").open("w", newline="") as stream:
                w = csv.DictWriter(stream, list(rows[0])); w.writeheader(); w.writerows(rows)
            get = {(r["frame_id"], r["variant"], r["measurement"]): r["wall_median_ms"] for r in rows}
            used = sorted({r["frame_id"] for r in rows})
            frame = lambda v: np.array([get[(f, v, "full")] for f in used])
            ci = lambda d: [float(x) for x in np.percentile(np.random.default_rng(7331).choice(d, (2000, len(d))).mean(1), (2.5, 97.5))]
            d16, d4 = frame("selective") - frame("fp16_star"), frame("selective") - frame("fp4")
            summary[config] = {"operator": name, "frames": len(used),
                               "frame_ms": {v: float(frame(v).mean()) for v in harnesses},
                               "backbone_ms": {v: float(np.mean([get[(f, v, "full")] - get[(f, v, "ablation")] for f in used]))
                                               for v in harnesses},
                               "selective_minus_fp16_star": [float(d16.mean())] + ci(d16),
                               "selective_minus_fp4": [float(d4.mean())] + ci(d4)}
            summary[config]["B1_latency_holds"] = ci(d16)[1] < 0 and ci(d4)[1] < 0
            print(config, json.dumps(summary[config]), flush=True)
            for h in harnesses.values():
                h.remove_diagnostics()
            del fp4, fp16, selective, harnesses; torch.cuda.empty_cache()
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
