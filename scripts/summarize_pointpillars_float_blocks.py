"""Freeze block-scoped floating arithmetic evidence without inventing fused operator identities."""
import argparse,json,re,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.summarize_native_float_deconv import weighted_sites
from src.data.kitti_manifest import sha256
from src.pipeline.study_backends import verify_record


def validate_block_coverage(kernels,setup):
    expected={"blocks.0":4,"blocks.1":6,"blocks.2":6}
    branches=(1,2) if setup["dataset"]=="nuscenes" else (0,1,2)
    expected.update({"deblocks."+str(i)+".0":1 for i in branches})
    if setup["dataset"]=="nuscenes": expected["deblocks.0"]=1
    if dict(Counter(r["logical_range"] for r in kernels))!=expected or len(kernels)!=19:
        raise ValueError("Complete scoped nineteen-weighted-kernel coverage required")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--setup",type=Path,required=True);args=p.parse_args()
    output=args.root/"block_proof.json"
    if output.exists(): raise FileExistsError(output)
    setup,_=verify_record(args.setup)
    capture_path=args.root/"capture/capture.json";capture,_=verify_record(capture_path)
    precision=capture["precision"]
    if (capture["setup_sha256"]!=sha256(args.setup) or capture["frame"]!=setup["calibration_ids"][0]
        or capture["warmup_calls"]!=10 or not capture["diagnostic_hooks_removed"]):
        raise ValueError("Steady frozen training capture required")
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    report_path=args.root/"cache"/("native_"+precision+".ncu-rep")
    report=ncu_report.load_report(str(report_path))
    if report.num_ranges()!=1: raise ValueError("One profiler range required")
    group=report.range_by_idx(0);kernels=[];lines=[]
    for i in range(group.num_actions()):
        action=group.action_by_idx(i)
        if tuple(action.metric_by_name("device__attribute_compute_capability_"+p).as_uint64() for p in ("major","minor"))!=(12,0):
            raise ValueError("SM120 required")
        stack=list(action.nvtx_state().domain_by_id(0).push_pop_ranges())
        matches=[re.fullmatch(r"bmq_pointpillars_(dense_block|deconv)_"+precision+r":(.+)",s) for s in stack]
        matches=[m for m in matches if m is not None]
        if len(matches)!=1: raise ValueError("Unique scoped weighted range required")
        component,logical=matches[0].groups()
        metric=action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids(): raise ValueError("Executed PC-correlated counters required")
        pcs=metric.correlation_ids()
        if pcs.num_instances()!=metric.num_instances(): raise ValueError("PC/counter mismatch")
        sites=[(action.sass_by_pc(pcs.as_uint64(j)).strip(),metric.as_uint64(j)) for j in range(metric.num_instances())]
        native=weighted_sites(sites,precision)
        if not native: continue
        layer=None
        if component=="dense_block":
            domains=[action.nvtx_state().domain_by_id(d) for d in action.nvtx_state().domains() if action.nvtx_state().domain_by_id(d).name()=="TensorRT"]
            if len(domains)!=1: raise ValueError("TRT scope missing")
            trt_stack=list(domains[0].push_pop_ranges())
            if len(trt_stack)!=2 or trt_stack[0]!="ExecutionContext::enqueue": raise ValueError("TRT execution stack mismatch")
            layer=trt_stack[1]
        identified=(component=="deconv") or not layer.startswith("{ForeignNode[")
        kernels.append({"pipeline":"pointpillars","dataset":setup["dataset"],"precision":precision,
            "logical_range":logical,"logical_operator":("backbone_2d."+logical+("/"+layer if layer else "")) if identified else None,
            "operator_identity_verified":identified,"trt_execution_group":layer,
            "component":"dense_conv" if component=="dense_block" else "deconv_gemm",
            "kernel_name":action.name(action.NameBase_DEMANGLED),
            "opcodes":sorted({r["opcode"] for r in native}),"accumulator_precision":"FP32",
            "executed_native_instruction_sites":sum(r["executions"]>0 for r in native),
            "native_instruction_execution_sum":sum(r["executions"] for r in native)})
        lines.extend([logical+" group="+str(layer)]+[a+" executed="+str(c) for a,c in sites if re.search(r"\b(?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.",a)]+[""])
    validate_block_coverage(kernels,setup)
    filtered=args.root/"block_native_instructions.txt";filtered.write_text("\n".join(lines))
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "kind":"pointpillars_block_scoped_float_arithmetic_prerequisite","pipeline":"pointpillars","dataset":setup["dataset"],
        "precision":precision,"setup_sha256":sha256(args.setup),"weighted_kernel_count":19,"weighted_fallbacks":[],
        "kernels":kernels,"individually_identified_weighted_operators":sum(r["operator_identity_verified"] for r in kernels),
        "scope":"Nineteen executed requested-precision weighted kernels scoped to backbone blocks/deblocks; opaque TRT foreign nodes do not establish individual internal operator mapping",
        "measurement_contract_review":"pending; individual fused operator identity and shape/tactic policy remain required",
        "phase_b_ready":False,"study_results":False,"latency":"not benchmarked","accuracy":"not evaluated",
        "artifacts":{name:{"path":str(p),"sha256":sha256(p)} for name,p in
            (("report",report_path),("capture",capture_path),("instructions",filtered))},
        "implementation_sha256":{**capture["implementation_sha256"],str(Path(__file__)):sha256(Path(__file__)),
            "scripts/summarize_native_float_deconv.py":sha256(Path("scripts/summarize_native_float_deconv.py"))}}
    output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","dataset":record["dataset"],"precision":precision,
        "weighted_kernels":19,"individually_identified":record["individually_identified_weighted_operators"]}),flush=True)


if __name__=="__main__": main()
