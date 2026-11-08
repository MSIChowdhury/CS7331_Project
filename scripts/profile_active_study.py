"""Collect scoped CPU/GPU counters in a separate, prerequisite-gated pass."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import sys
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import require_active_study_gate as require_study_gate, approved_scope
from src.pipeline.active_precision_contract import require_active_precision_contract as require_precision_contract
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS
from src.profiling.hardware import run_profile

# The worker always runs 100 passes. Nsight replays every launch (about 4.6/s on DSVT FP4), so 100 profiled passes
# cannot fit run_profile's ten-minute bound: gpu_command profiles only the first backbone range instance.
PROFILED_PASSES={"cpu":100,"gpu":1}

def worker_command(args,core):
    command=[sys.executable,"-m","scripts.run_active_study","--inventory",str(args.inventory),
             "--precision-contract",str(args.precision_contract),"--manifest",str(args.manifest),"--config",args.config,"--precision",args.precision,
             "--profile-stage",args.stage,"--frames","1","--core",str(core),
             "--output",str(args.output/"cache"/"worker")]
    if args.matched_baseline:
        command+=["--matched-baseline",args.matched_baseline]
    return command

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory",type=Path,required=True)
    parser.add_argument("--precision-contract",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,default=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json"))
    parser.add_argument("--config",choices=[s["id"] for s in CONFIGURATIONS],required=True)
    parser.add_argument("--precision",choices=PRECISIONS,required=True)
    parser.add_argument("--mode",choices=("cpu","gpu"),required=True)
    parser.add_argument("--stage",choices=("preprocess","encode","backbone","nms"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--core",type=int)
    parser.add_argument("--matched-baseline",choices=[t for t in PRECISIONS if t!="fp16"],
                        help="Profile the matched FP16 baseline of this tier's family")
    parser.add_argument("--timeout-minutes",type=int,default=10,
                        help="Hard bound on the profiled run; raised only for SECOND INT8 (approved 2026-11-08)")
    args=parser.parse_args()
    _,scope=approved_scope()
    inventory=json.loads(args.inventory.read_text())
    require_study_gate(inventory)
    require_precision_contract(args.precision_contract,args.inventory)
    if args.mode=="gpu" and args.stage!="backbone":
        parser.error("Committed Nsight Compute scope is the adjustable backbone")
    if args.mode=="cpu" and args.stage not in ("preprocess","encode"):
        parser.error("Committed perf scope is preprocessing and encoder CPU portions")
    core=args.core if args.core is not None else min(os.sched_getaffinity(0))
    if core not in os.sched_getaffinity(0):raise ValueError("CPU core outside allowed affinity")
    result=run_profile(worker_command(args,core),args.mode,args.output,core,args.timeout_minutes)
    worker_record=json.loads((args.output/"cache"/"worker"/"run.json").read_text())
    if worker_record["status"]!="passed":raise ValueError("Profiler worker did not pass the native ablation checks")
    spec=next(s for s in CONFIGURATIONS if s["id"]==args.config)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"phase_b_hardware_counters",
            "pipeline":spec["pipeline"],"dataset":spec["dataset"],"backbone_precision":args.precision,
            "stage":args.stage,"mode":args.mode,"status":"passed","executed_passes":100,"profiled_passes":PROFILED_PASSES[args.mode],"timeout_minutes":args.timeout_minutes,
            "matched_baseline":worker_record.get("matched_baseline"),"inventory_sha256":sha256(args.inventory),
            "precision_contract_sha256":sha256(args.precision_contract),"counter_csv_sha256":sha256(result["output"]),"study_latency":"Never use profiler timings as batch latency",
            "classification":"Requires interpretation of measured counters; no automatic roofline claim",**result}
    record["scope"]=scope
    record["implementation_sha256"]={str(Path(__file__)):sha256(Path(__file__))}
    if args.mode == "cpu":
        from src.profiling.hardware import parse_cpu_counters
        record["counters"] = parse_cpu_counters(result["output"])
        if any(c["status"] != "passed" for c in record["counters"]):
            record["status"] = "passed_with_gap"
    (args.output/"hardware.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))
if __name__=="__main__":
    main()
