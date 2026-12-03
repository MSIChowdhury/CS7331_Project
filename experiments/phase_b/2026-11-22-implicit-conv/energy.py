"""Energy of implicit FP4 vs production FP16 (descriptive, registered 2026-11-23 before measuring). bmq:sparse-int8, GPU,
with /sys/devices/virtual/powercap mounted at /host-powercap. Same method as the study (src/metrics/energy.py): per
frame and variant, full frame, 10 warmups, then one N=200 x 10 ms NVML + RAPL window with idle subtracted; variant
order shuffled per frame (seed 7331), core 2. Implicit FP4 uses A5 biases (bias values only; same kernels as A4).
Ratio of means over paired frames with a 95% frame bootstrap (scripts.energy_summary.ratio).
  python experiments/phase_b/2026-11-22-implicit-conv/energy.py --frames 50 --output DIR"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.energy_summary import ratio
from src.metrics.energy import EnergyMeter
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec

spec_ = importlib.util.spec_from_file_location("e2e", Path(__file__).with_name("e2e.py"))
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=50); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--configs", nargs="+", default=list(fe.CONFIGS))
    p.add_argument("--qat", action="store_true", help="fine-tuned A7 weights instead of A5 biases (same kernels)")
    p.add_argument("--int8", action="store_true", help="Y8 (2026-12-02): add best INT8 (TensorRT INT8 chains, X2b)")
    args = p.parse_args()
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    rng, deadline, summary = random.Random(7331), time.monotonic() + 3.9 * 3600, {}
    with torch.inference_mode():
        for config in args.configs:
            spec, entry, root, fp4, frames = fe.setup(config)
            production = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
            best = None
            if args.int8:
                best = e2e.best_harness(spec, entry, root); best._bmq_config = config
            names = ("production_fp16", "fp4_implicit") + (("int8_best",) if args.int8 else ())

            def bind(mode):
                fu.configure(None); ic.remove(fp4.model)
                if best is not None:
                    ic.remove(best.model)
                if mode == "int8":
                    e2e.bind_best(best, "int8")
                if mode == "implicit":
                    fu.configure_f3("fp4"); e2e.install(config, fp4, entry, True, bias_correct=not args.qat, qat=args.qat)

            bind("implicit"); fu.configure(None); ic.remove(fp4.model)  # builds/caches A4 + A5 state first
            meter, rows = EnergyMeter(), []
            for i, frame in enumerate(frames[:args.frames]):
                calls = {}
                for name, h, mode in (("production_fp16", production, None), ("fp4_implicit", fp4, "implicit"),
                                      ("int8_best", best, "int8"))[:len(names)]:
                    bind(mode)
                    raw = h.load_frame(frame); cached, hb, _ = h.check_frame(raw)
                    calls[name] = (mode, h.condition(raw, "full", "full", cached, hb))
                order = list(calls); rng.shuffle(order)
                for name in order:
                    mode, fn = calls[name]
                    bind(mode)
                    for _ in range(10):
                        fn()
                    r = meter.measure(fn, deadline)
                    rows.append({"config": config, "frame_id": frame, "variant": name, "iterations": r["iterations"],
                                 "latency_ms": 1000 * r["duration_seconds"] / r["iterations"],
                                 "gpu_mj": r["gpu_idle_subtracted_mj_per_iteration"],
                                 "cpu_mj": r["cpu_package_idle_subtracted_mj_per_iteration"]})
                if (i + 1) % 10 == 0:
                    print(f"{config} frame {i + 1}", flush=True)
            bind(None); meter.close()
            with (args.output / f"{config}.csv").open("w", newline="") as stream:
                w = csv.DictWriter(stream, list(rows[0])); w.writeheader(); w.writerows(rows)
            get = {(r["frame_id"], r["variant"]): r for r in rows}
            used = sorted({r["frame_id"] for r in rows})
            col = lambda v, k: [get[(f, v)][k] if k != "total" else get[(f, v)]["gpu_mj"] + get[(f, v)]["cpu_mj"] for f in used]
            boot = np.random.default_rng(7331)
            summary[config] = {"frames": len(used), "idle_gpu_w": meter.idle["gpu_power_w"],
                               "mean_mj": {v: float(np.mean(col(v, "total"))) for v in names},
                               **{f"implicit_over_production_{k}": [float(x) for x in ratio(col("fp4_implicit", k), col("production_fp16", k), boot)]
                                  for k in ("total", "gpu_mj", "cpu_mj", "latency_ms")}}
            if args.int8:
                for k in ("total", "latency_ms"):
                    summary[config][f"int8_over_production_{k}"] = [float(x) for x in ratio(col("int8_best", k), col("production_fp16", k), boot)]
                    summary[config][f"int8_over_implicit_{k}"] = [float(x) for x in ratio(col("int8_best", k), col("fp4_implicit", k), boot)]
            print(config, json.dumps(summary[config]), flush=True)
            for h in (fp4, production, best):
                if h is not None:
                    h.remove_diagnostics()
            del fp4, production, best; torch.cuda.empty_cache()
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
