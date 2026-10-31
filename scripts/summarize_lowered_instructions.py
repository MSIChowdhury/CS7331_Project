"""Require executed native weighted arithmetic at every operator of one lowered-family tier."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from src.data.kitti_manifest import sha256

# Weighted MMA opcode per tier; any other MMA/dp4a opcode inside a weighted range fails.
PATTERNS={"fp16":r"HMMA\.\d+\.F32","bf16":r"HMMA\.\d+\.F32\.BF16","fp8":r"QMMA\.\d+\.F32\.E4M3\.E4M3",
    "int8":r"IMMA\.\d+\.S32\.S8\.S8|IMMA\.\d+\.S8\.S8","fp4":r"OMMA\.SF\.\d+\.F32\.E2M1\.E2M1\.UE4M3\.4X"}
OPERAND_PRECISION={"fp16":"FP16/FP16","bf16":"BF16/BF16","fp8":"E4M3/E4M3","int8":"S8/S8","fp4":"E2M1/E2M1 (UE4M3 block scales)"}
ACCUMULATOR={"fp16":"FP32","bf16":"FP32","fp8":"FP32","int8":"INT32","fp4":"FP32"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--setup",type=Path,required=True)
    args=p.parse_args()
    if (args.root/"proof.json").exists(): raise FileExistsError(args.root/"proof.json")
    setup=json.loads(args.setup.read_text());capture_path=args.root/"capture/capture.json"
    capture=json.loads(capture_path.read_text());precision=capture["precision"]
    if (setup["status"]!="passed" or capture["status"]!="passed" or capture["warmup_calls"]!=10
            or capture["setup_sha256"]!=sha256(args.setup) or capture["dataset"]!=setup["dataset"]
            or not capture["diagnostic_hooks_removed"] or capture["frame"]!=setup["calibration_ids"][0]):
        raise ValueError("Steady actual frozen training capture required")
    for name,expected in capture["implementation_sha256"].items():
        if sha256(Path(name))!=expected: raise ValueError("Capture implementation changed: "+name)
    expected={op["name"] for op in setup["reference_checks"][precision]["operators"]}
    if len(expected)!=setup["weighted_operators_per_tier"]: raise ValueError("Setup operator inventory incomplete")
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    report_path=args.root/"cache"/("native_"+precision+".ncu-rep")
    report=ncu_report.load_report(str(report_path))
    if report.num_ranges()!=1: raise ValueError("One scoped capture required")
    group=report.range_by_idx(0);operators={};lines=[]
    for index in range(group.num_actions()):
        action=group.action_by_idx(index)
        capability=tuple(action.metric_by_name("device__attribute_compute_capability_"+part).as_uint64() for part in ("major","minor"))
        if capability!=(12,0): raise ValueError("RTX 5080 capability 12.0 required")
        ranges=list(action.nvtx_state().domain_by_id(0).push_pop_ranges())
        identities=[re.fullmatch(r"bmq_lowered_"+precision+r":(.+)",x) for x in ranges]
        identities=[x.group(1) for x in identities if x is not None]
        if len(identities)!=1 or identities[0] not in expected: raise ValueError("Unique lowered NVTX identity required")
        metric=action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids(): raise ValueError("PC-correlated counters missing")
        pcs=metric.correlation_ids()
        if pcs.num_instances()!=metric.num_instances(): raise ValueError("Counter/PC count mismatch")
        native=[]
        for j in range(metric.num_instances()):
            pc=pcs.as_uint64(j);assembly=action.sass_by_pc(pc).strip();executions=metric.as_uint64(j)
            hit=re.search(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.[A-Z0-9.]+)\b",assembly)
            if hit is None: continue
            if re.fullmatch(PATTERNS[precision],hit.group(1)) is None:
                raise ValueError("Wrong weighted arithmetic at "+identities[0]+": "+hit.group(1))
            native.append({"opcode":hit.group(1),"executions":executions})
            lines.append(identities[0]+" "+hex(pc)+" "+assembly+" executed="+str(executions))
        if not native: continue
        row=operators.setdefault(identities[0],{"logical_operator":identities[0],"kernels":[],
            "native_instruction_variants":set(),"static_native_instruction_sites":0,
            "executed_native_instruction_sites":0,"native_instruction_execution_sum":0})
        row["kernels"].append({"kernel_id":index,"kernel_name":action.name(action.NameBase_DEMANGLED)})
        row["native_instruction_variants"].update(r["opcode"] for r in native)
        row["static_native_instruction_sites"]+=len(native)
        row["executed_native_instruction_sites"]+=sum(r["executions"]>0 for r in native)
        row["native_instruction_execution_sum"]+=sum(r["executions"] for r in native)
    if set(operators)!=expected or any(r["native_instruction_execution_sum"]<=0 for r in operators.values()):
        raise ValueError("Executed native arithmetic missing at: "+", ".join(sorted(expected-set(operators))))
    kernels=[{**r,"native_instruction_variants":sorted(r["native_instruction_variants"]),
        "weighted_operand_instruction_precision":OPERAND_PRECISION[precision],
        "matrix_accumulator_precisions":[ACCUMULATOR[precision]],"accumulator_precision":ACCUMULATOR[precision],
        "compute_capability":"12.0"} for _,r in sorted(operators.items())]
    filtered=args.root/"native_instructions.txt";filtered.write_text("\n".join(lines)+"\n")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "configuration":setup["configuration"],"pipeline":setup["pipeline"],"dataset":setup["dataset"],"precision":precision,
        "setup_sha256":sha256(args.setup),"frame":capture["frame"],"warmup_calls":10,
        "native_weighted_kernel_count":len(kernels),"weighted_fallbacks":[],"kernels":kernels,
        "matrix_accumulator_operator_counts":dict(Counter(k["accumulator_precision"] for k in kernels)),
        "artifacts":{label:{"path":str(path),"sha256":sha256(path)} for label,path in (
            ("report",report_path),("capture",capture_path),("filtered_instructions",filtered))},
        "implementation_sha256":{**capture["implementation_sha256"],str(Path(__file__)):sha256(Path(__file__))},
        "study_results":False,"phase_b_ready":False,"latency":"not benchmarked",
        "scope":"Executed weighted arithmetic on one frozen training frame; shape/tactic generalization not established",
        "accumulator_basis":"Executed MMA instruction types with PC-correlated counters inside each operator's NVTX range",
        "counter_reader":"Nsight Compute Python Report Interface; inst_executed PC-correlated with sass_by_pc"}
    (args.root/"proof.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","operators":len(kernels),"variants":sorted({v for k in kernels for v in k["native_instruction_variants"]})}),flush=True)


if __name__=="__main__":
    main()
