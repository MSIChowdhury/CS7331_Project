"""Require executed weighted arithmetic at each of 19 PointPillars operators."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from scripts.summarize_second_fp16_instructions import fp16_matrix_sites
from src.data.kitti_manifest import sha256


def int8_weighted_sites(sites):
    result=[]
    for assembly,executions in sites:
        hit=re.search(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.[A-Z0-9.]+)\b",assembly)
        if hit is None: continue
        opcode=hit.group(1)
        if re.fullmatch(r"(?:IMMA\.\d+\.S8\.S8(?:\.SAT)?|IDP\.4A\.S8\.S8)",opcode) is None:
            raise ValueError("Not signed W8A8 weighted arithmetic: "+opcode)
        if not isinstance(executions,int) or executions<0:
            raise ValueError("Invalid execution count")
        result.append({"opcode":opcode,"executions":executions,"matrix_accumulator_precision":"INT32"})
    if not result or not any(row["executions"]>0 for row in result):
        raise ValueError("Executed weighted integer instructions required")
    return result


def validate_coverage(kernels, setup, precision):
    counts={"dense_conv":17,"deconv_gemm":2} if setup["dataset"]=="nuscenes" else {"dense_conv":16,"deconv_gemm":3}
    if dict(Counter(k["component"] for k in kernels))!=counts or len(kernels)!=19:
        raise ValueError("All 19 weighted operators required")
    rows=[("blocks."+str(row["block"]),row,count) for row,count in zip(setup["blocks"],(4,6,6))]
    if setup["dataset"]=="nuscenes": rows.append(("deblocks.0",setup["downsample"],1))
    expected_keys=set()
    for branch,row,count in rows:
        expected=set(row["engines"][precision]["coverage"][precision+"_layers"])
        actual=[k["engine_layer"] for k in kernels if k["component"]=="dense_conv" and k["logical_range"]==branch]
        if len(expected)!=count or len(actual)!=count or set(actual)!=expected:
            raise ValueError("Individual weighted TRT layer mapping missing or duplicated")
        expected_keys.update("backbone_2d."+branch+"/"+name for name in expected)
    expected_deconv={"deblocks."+str(i)+".0" for i in ((1,2) if setup["dataset"]=="nuscenes" else (0,1,2))}
    actual=[k["logical_range"] for k in kernels if k["component"]=="deconv_gemm"]
    if len(actual)!=len(expected_deconv) or set(actual)!=expected_deconv:
        raise ValueError("Individual GEMM branch mapping missing or duplicated")
    expected_keys.update("backbone_2d."+name for name in expected_deconv)
    actual_keys=[k["logical_operator"] for k in kernels]
    if len(set(actual_keys))!=19 or set(actual_keys)!=expected_keys:
        raise ValueError("Complete unique logical weighted identities required")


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
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    report_path=args.root/"cache"/("native_"+precision+".ncu-rep")
    report=ncu_report.load_report(str(report_path))
    if report.num_ranges()!=1: raise ValueError("One scoped capture required")
    group=report.range_by_idx(0);kernels=[];lines=[]
    for index in range(group.num_actions()):
        action=group.action_by_idx(index)
        capability=tuple(action.metric_by_name("device__attribute_compute_capability_"+part).as_uint64() for part in ("major","minor"))
        if capability!=(12,0): raise ValueError("RTX 5080 capability 12.0 required")
        ranges=list(action.nvtx_state().domain_by_id(0).push_pop_ranges())
        identities=[re.fullmatch(r"bmq_pointpillars_(dense_block|deconv)_"+precision+r":(.+)",x) for x in ranges]
        identities=[x for x in identities if x is not None]
        if len(identities)!=1: raise ValueError("Unique weighted PointPillars NVTX identity required")
        identity=identities[0];component="dense_conv" if identity.group(1)=="dense_block" else "deconv_gemm"
        metric=action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids(): raise ValueError("PC-correlated counters missing")
        pcs=metric.correlation_ids()
        if pcs.num_instances()!=metric.num_instances(): raise ValueError("Counter/PC count mismatch")
        sites=[(pcs.as_uint64(j),action.sass_by_pc(pcs.as_uint64(j)).strip(),metric.as_uint64(j)) for j in range(metric.num_instances())]
        native=(fp16_matrix_sites if precision=="fp16" else int8_weighted_sites)([(a,e) for _,a,e in sites])
        layer=None
        if component=="dense_conv":
            domains=[action.nvtx_state().domain_by_id(d) for d in action.nvtx_state().domains()
                if action.nvtx_state().domain_by_id(d).name()=="TensorRT"]
            if len(domains)!=1: raise ValueError("TRT domain missing")
            stack=list(domains[0].push_pop_ranges())
            if len(stack)!=2 or stack[0]!="ExecutionContext::enqueue": raise ValueError("TRT layer stack mismatch")
            layer=stack[1]
        logical="backbone_2d."+identity.group(2)+("/"+layer if layer else "")
        accum=sorted({r["matrix_accumulator_precision"] for r in native if r["executions"]>0})
        kernels.append({"kernel_id":index,"component":component,"logical_range":identity.group(2),
            "logical_operator":logical,"engine_layer":layer,"kernel_name":action.name(action.NameBase_DEMANGLED),
            "nvtx_stack":ranges,"compute_capability":"12.0",
            "weighted_operand_instruction_precision":"FP16/FP16" if precision=="fp16" else "S8/S8",
            "native_instruction_variants":sorted({r["opcode"] for r in native}),
            "static_native_instruction_sites":len(native),"executed_native_instruction_sites":sum(r["executions"]>0 for r in native),
            "native_instruction_execution_sum":sum(r["executions"] for r in native),
            "matrix_accumulator_precisions":accum,
            "integer_weighted_execution": ("SIMT signed dp4a" if any(r["opcode"].startswith("IDP.") for r in native) else "Tensor Core MMA") if precision=="int8" else None,"accumulator_precision":accum[0] if len(accum)==1 else "per-instruction mixed"})
        lines.extend([logical,action.name(action.NameBase_DEMANGLED)])
        lines.extend(hex(pc)+" "+assembly+" executed="+str(executions) for pc,assembly,executions in sites
            if re.search(r"\b(?:HMMA|IMMA|IDP)\.",assembly))
        lines.append("")
    validate_coverage(kernels,setup,precision)
    filtered=args.root/"native_instructions.txt";filtered.write_text("\n".join(lines).rstrip()+"\n")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "pipeline":"pointpillars","dataset":setup["dataset"],"precision":precision,
        "setup_sha256":sha256(args.setup),"frame":capture["frame"],"warmup_calls":10,
        "native_weighted_kernel_count":19,"weighted_fallbacks":[],
        "coverage":dict(Counter(k["component"] for k in kernels)),"kernels":kernels,
        "matrix_accumulator_operator_counts":dict(Counter(k["accumulator_precision"] for k in kernels)),
        "artifacts":{label:{"path":str(path),"sha256":sha256(path)} for label,path in (
            ("report",report_path),("capture",capture_path),("filtered_instructions",filtered))},
        "implementation_sha256":{**capture["implementation_sha256"],str(Path(__file__)):sha256(Path(__file__)),
            "scripts/summarize_second_fp16_instructions.py":sha256(Path("scripts/summarize_second_fp16_instructions.py"))},
        "study_results":False,"phase_b_ready":False,"latency":"not benchmarked",
        "scope":"Executed weighted arithmetic on one frozen training frame; shape/tactic generalization not established",
        "accumulator_basis":"Executed HMMA/IMMA accumulator types or signed four-way IDP.4A with INT32 accumulator; separate from FP32 output/bias/scaling",
        "deconv_int32_bound":"K <= 256; signed INT8 absolute dot bound <= 256*128*128 = 4194304 < INT32 max; saturating IMMA cannot change these GEMM results",
        "counter_reader":"Nsight Compute Python Report Interface; inst_executed PC-correlated with sass_by_pc"}
    (args.root/"proof.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","coverage":record["coverage"],"accumulators":record["matrix_accumulator_operator_counts"]}),flush=True)


if __name__=="__main__":
    main()
