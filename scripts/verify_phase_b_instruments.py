"""Synthetic instrument checks only: no detector latency, energy or E1-E4 result."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import torch

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("cpu","gpu"))
    parser.add_argument("--perf-control",type=Path)
    parser.add_argument("--perf-ack",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.worker=="cpu":
        from src.profiling.hardware import counter_control
        values=list(range(20000))
        sum(x*x for x in values)
        counter_control(args.perf_control,args.perf_ack,"enable")
        try:
            for _ in range(100):sum(x*x for x in values)
        finally:counter_control(args.perf_control,args.perf_ack,"disable")
        return
    if args.worker=="gpu":
        with torch.inference_mode():
            x=torch.ones(128,128,device="cuda");x@x;torch.cuda.synchronize()
            for _ in range(3):
                with torch.cuda.nvtx.range("bmq_backbone"):
                    x@x
            torch.cuda.synchronize()
        return
    if args.output is None:parser.error("Instrument check requires --output")
    args.output.mkdir(parents=True,exist_ok=False)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"synthetic_instrument_sanity",
            "study_results":False,"status":"running"}
    try:
        from src.metrics.energy import EnergyMeter
        from src.profiling.hardware import run_profile, CPU_EVENTS, GPU_METRICS
        torch.set_num_threads(1)
        core=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{core})
        x=torch.ones(128,128,device="cuda")
        with torch.inference_mode():
            x@x;torch.cuda.synchronize()
            meter=EnergyMeter()
            try:
                sample=meter.measure(lambda:x@x,time.monotonic()+20)
                if sample["samples"]!=200 or sample["iterations"]<=0:
                    raise AssertionError("Incomplete N=200 energy window")
                record["energy"]={"status":"passed","summary":sample}
            finally:meter.close()
        worker=[sys.executable,"-m","scripts.verify_phase_b_instruments","--worker"]
        record["perf"]=run_profile([*worker,"cpu"],"cpu",args.output/"cache"/"perf",core)
        text=Path(record["perf"]["output"]).read_text()
        from src.profiling.hardware import parse_cpu_counters
        counters = parse_cpu_counters(record["perf"]["output"])
        record["perf"]["counters"] = counters
        record["perf"]["unavailable"] = [r["event"] for r in counters if r["status"] != "passed"]
        if any(r["status"] != "passed" for r in counters if r["event"] != "LLC-load-misses"):
            raise AssertionError("Primary perf counters unavailable")
        record["ncu"]=run_profile([*worker,"gpu"],"gpu",args.output/"cache"/"ncu",core)
        text=Path(record["ncu"]["output"]).read_text()
        if any(m not in text for m in GPU_METRICS):
            raise AssertionError("NVTX-filtered ncu did not produce all requested GPU metrics")
        record["status"]="passed_with_gap" if record["perf"]["unavailable"] else "passed"
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        raise
    finally:
        (args.output/"instrument_check.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":record["status"],"study_results":False},indent=2))
if __name__=="__main__":
    main()
