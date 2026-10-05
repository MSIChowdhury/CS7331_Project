"""Require executed signed INT8 MMA for every logical SECOND weighted operator."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from src.data.kitti_manifest import sha256


def read_capture(root, name, capture):
    # The CLI CSV contains unescaped quotes in nested TensorRT NVTX JSON.
    # Use the installed report API and PC-correlated counters directly.
    import sys
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    cache=root/"cache"
    report_path=cache/(name+"_int8.ncu-rep")
    report=ncu_report.load_report(str(report_path))
    if report.num_ranges()!=1:
        raise ValueError("Expected one scoped capture range")
    group=report.range_by_idx(0)
    record=json.loads(capture.read_text())
    if record["status"]!="passed" or record["warmup_calls"]!=10:
        raise ValueError("Successful steady production capture required")
    result,filtered=[],[]
    for index in range(group.num_actions()):
        action=group.action_by_idx(index)
        major=action.metric_by_name("device__attribute_compute_capability_major").as_uint64()
        minor=action.metric_by_name("device__attribute_compute_capability_minor").as_uint64()
        if (major,minor)!=(12,0):
            raise ValueError("Unexpected compute capability")
        default=action.nvtx_state().domain_by_id(0)
        ranges=list(default.push_pop_ranges())
        matches=[re.fullmatch(r"bmq_second_(padded_int8|dense_block_int8|deconv_int8):(.+)",x) for x in ranges]
        matches=[x for x in matches if x is not None]
        if len(matches)!=1:
            raise ValueError("Unique weighted production NVTX identity required")
        weighted=matches[0]
        kind={"padded_int8":"sparse","dense_block_int8":"dense_conv","deconv_int8":"deconv_gemm"}[weighted.group(1)]
        metric=action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids():
            raise ValueError("PC-correlated instruction execution counters missing")
        pcs=metric.correlation_ids()
        if pcs.num_instances()!=metric.num_instances():
            raise ValueError("Program-counter instance coverage mismatch")
        native=[]
        for i in range(metric.num_instances()):
            pc=pcs.as_uint64(i)
            assembly=action.sass_by_pc(pc).strip()
            match=re.search(r"\b(IMMA\.[A-Z0-9.]+)\b",assembly)
            if match:
                native.append({"opcode":match.group(1),"executions":metric.as_uint64(i),
                    "source_line":hex(pc)+" "+assembly+" executed="+str(metric.as_uint64(i))})
        if not native or any(re.fullmatch(r"IMMA\.\d+\.S8\.S8(?:\.SAT)?", x["opcode"]) is None for x in native):
            raise ValueError("Executed signed W8A8 instruction proof incomplete")
        executed=sum(x["executions"]>0 for x in native)
        total=sum(x["executions"] for x in native)
        if not executed or total<=0:
            raise ValueError("Static instructions cannot verify execution")
        engine_layer=None
        if kind=="dense_conv":
            trt_domains=[action.nvtx_state().domain_by_id(d) for d in action.nvtx_state().domains()
                         if action.nvtx_state().domain_by_id(d).name()=="TensorRT"]
            if len(trt_domains)!=1:
                raise ValueError("TensorRT weighted layer identity missing")
            trt_ranges=list(trt_domains[0].push_pop_ranges())
            if len(trt_ranges)!=2 or trt_ranges[0]!="ExecutionContext::enqueue":
                raise ValueError("Unexpected TensorRT weighted NVTX stack")
            engine_layer=trt_ranges[1]
        kernel_name=action.name(action.NameBase_DEMANGLED)
        result.append({"report":name,"kernel_id":index,"component":kind,"logical_range":weighted.group(2),
            "kernel_name":kernel_name,"nvtx_stack":ranges,"engine_layer":engine_layer,"compute_capability":"12.0",
            "grid":[action.metric_by_name("launch__grid_dim_"+axis).as_uint64() for axis in ("x","y","z")],
            "block":[action.metric_by_name("launch__block_dim_"+axis).as_uint64() for axis in ("x","y","z")],
            "stream":action.metric_by_name("launch__stream_id").as_uint64(),
            "native_instruction_variants":sorted(set(x["opcode"] for x in native)),
            "static_native_instruction_sites":len(native),"executed_native_instruction_sites":executed,
            "native_instruction_execution_sum":total,"accumulator_precision":"INT32",
            "accumulator_basis":"Signed integer MMA IMMA; separate from FP32 output/bias/scaling",
            "saturating_integer_mma":any(x["opcode"].endswith(".SAT") for x in native)})
        filtered.extend([f"{name} kernel {index} {kind} {weighted.group(2)}",kernel_name])
        filtered.extend(x["source_line"] for x in native)
        filtered.append("")
    artifacts={}
    for label,path in (("report",report_path),("source",cache/(name+"_source.txt")),("capture",capture)):
        artifacts[name+"_"+label]={"path":str(path),"sha256":sha256(path)}
    return result,filtered,artifacts,record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    args=p.parse_args()
    kernels,filtered,artifacts=[],[],{}
    captures=[]
    for name,folder in (("native","capture"),("deconv","capture_deconv")):
        rows,lines,files,record=read_capture(args.root,name,args.root/folder/"capture.json")
        kernels.extend(rows)
        filtered.extend(lines)
        artifacts.update(files)
        captures.append(record)
    if any(record["setup_sha256"]!=captures[0]["setup_sha256"] or record["frame"]!=captures[0]["frame"]
           for record in captures):
        raise ValueError("Captures must use identical frozen frame and backend")
    coverage={name:sum(k["component"]==name for k in kernels) for name in ("sparse","dense_conv","deconv_gemm")}
    if coverage!={"sparse":12,"dense_conv":12,"deconv_gemm":2} or len(kernels)!=26:
        raise ValueError("Full 26-operator weighted coverage required")
    setup_path=Path("experiments/phase_a_setup/2026-10-05-second-gemm-native-int8/setup.json")
    setup=json.loads(setup_path.read_text())
    if {k["logical_range"] for k in kernels if k["component"]=="sparse"}!=set(setup["sparse_ranges"]):
        raise ValueError("Sparse layer identities disagree")
    for branch in ("blocks.0","blocks.1"):
        if sum(k["component"]=="dense_conv" and k["logical_range"]==branch for k in kernels)!=6:
            raise ValueError("Missing dense branch weighted instruction coverage")
    for block in setup["blocks"]:
        expected=set(block["engines"]["int8"]["coverage"]["int8_layers"])
        actual={k["engine_layer"] for k in kernels if k["component"]=="dense_conv"
                and k["logical_range"]=="blocks."+str(block["block"])}
        if actual!=expected or len(actual)!=6:
            raise ValueError("Individual TensorRT weighted layer instruction coverage missing")
    if {k["logical_range"] for k in kernels if k["component"]=="deconv_gemm"}!={"deblocks.0.0","deblocks.1.0"}:
        raise ValueError("Missing deconvolution instruction coverage")
    path=args.root/"native_instructions.txt"
    path.write_text("\n".join(filtered).rstrip()+"\n")
    artifacts["filtered_instructions"]={"path":str(path),"sha256":sha256(path)}
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "pipeline":"second","dataset":"kitti","precision":"int8","study_results":False,"phase_b_ready":False,
        "setup_sha256":captures[0]["setup_sha256"],"frame":captures[0]["frame"],"warmup_calls":10,
        "native_weighted_kernel_count":len(kernels),"coverage":coverage,"kernels":kernels,
        "artifacts":artifacts,"implementation_sha256":{**captures[0]["implementation_sha256"],
            str(Path(__file__)):sha256(Path(__file__))},
        "accumulator_precision":"INT32","weighted_operand_instruction_precision":"S8/S8",
        "deconv_accumulator_bound":"K is 128/256, signed INT8 dot-product absolute bound <= 256*128*128 = 4194304 < INT32 max; .SAT cannot change these outputs",
        "scope":"All 26 weighted operators, two scoped captures of one steady frozen training frame",
        "counter_reader":"Nsight Compute 2025.1.1 Python Report Interface; inst_executed correlated with sass_by_pc",
        "csv_limitation":"Nested TensorRT NVTX JSON has unescaped CLI CSV quotes; CLI CSV is not parsed as counter evidence",
        "instruction_count_unit":"Reported per-SASS-instruction executions; not FLOPs or per-element MACs",
        "latency":"not benchmarked","accuracy":"Linked full native accuracy is separate evidence"}
    (args.root/"proof.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","kernels":len(kernels),"coverage":coverage}),flush=True)


if __name__=="__main__":
    main()
