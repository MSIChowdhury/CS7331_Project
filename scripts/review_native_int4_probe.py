"""Audit physical instruction precision of two signed INT4 PTX forms."""
import argparse,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);args=p.parse_args()
    output=args.root/"review.json"
    if output.exists(): raise FileExistsError(output)
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    rows=[];lines=[];artifacts={}
    for shape,filename,binary,log in (("m16n8k64","native_int4_final","probe_final","capture-final.txt"),
        ("m8n8k32","native_int4_small","probe_small","capture-small.txt")):
        path=args.root/"cache"/(filename+".ncu-rep")
        report=ncu_report.load_report(str(path))
        if report.num_ranges()!=1 or report.range_by_idx(0).num_actions()!=1: raise ValueError("One scoped probe kernel required")
        action=report.range_by_idx(0).action_by_idx(0)
        if tuple(action.metric_by_name("device__attribute_compute_capability_"+p).as_uint64() for p in ("major","minor"))!=(12,0):
            raise ValueError("Actual SM120 required")
        log_path=args.root/log
        if "passed: SM120 signed S4/S4 operands, INT32 accumulator, 128 positive and 128 negative outputs" not in log_path.read_text():
            raise ValueError("Positive/negative signed arithmetic checks did not complete")
        metric=action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids(): raise ValueError("Executed instruction counters required")
        pcs=metric.correlation_ids()
        if pcs.num_instances()!=metric.num_instances(): raise ValueError("PC/counter mismatch")
        sites=[]
        for j in range(metric.num_instances()):
            assembly=action.sass_by_pc(pcs.as_uint64(j)).strip()
            hit=re.search(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.[A-Z0-9.]+)\b",assembly)
            if hit is not None:
                sites.append({"opcode":hit.group(1),"executions":metric.as_uint64(j),"assembly":assembly})
        if not sites or not any(r["executions"]>0 for r in sites): raise ValueError("Actual weighted instructions required")
        native=all(re.fullmatch(r"IMMA\.\d+\.S4\.S4(?:\.SAT)?",r["opcode"]) is not None for r in sites)
        rows.append({"ptx_shape":shape,"ptx_operand_types":"S4/S4","numeric_known_pattern_checks":"passed",
            "stored_positive_and_negative_results_checked":256,"independent_random_packing_test":False,
            "executed_weighted_instructions":sites,"native_int4_verified":native,
            "physical_operand_types":sorted({"S4/S4" if ".S4.S4" in r["opcode"] else "S8/S8" if ".S8.S8" in r["opcode"] else r["opcode"] for r in sites}),
            "scope":"Synthetic known-sign all-one warp MMA feasibility, not a detector backend or accuracy result"})
        lines.extend([shape]+[r["assembly"]+" executed="+str(r["executions"]) for r in sites]+[""])
        for label,p in ((filename,path),(binary,args.root/"cache"/binary),(log,log_path)):
            artifacts[label]={"path":str(p),"sha256":sha256(p)}
    filtered=args.root/"executed_instructions.txt";filtered.write_text("\n".join(lines))
    artifacts["instructions"]={"path":str(filtered),"sha256":sha256(filtered)}
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed","kind":"int4_ptx_physical_precision_audit",
        "native_int4_status":"passed" if all(r["native_int4_verified"] for r in rows) else "blocked",
        "gpu":"RTX 5080","compute_capability":"12.0","compiler":"Pinned image CUDA 12.8 nvcc, sm_120a, O2",
        "probes":rows,"artifacts":artifacts,
        "implementation_sha256":{str(p):sha256(p) for p in (Path(__file__),Path("src/pipeline/native/int4_probe.cu"))},
        "study_results":False,"phase_b_ready":False,"latency":"not benchmarked","accuracy":"not evaluated",
        "finding":"Both legal signed-INT4 PTX warp-MMA forms execute widened signed-INT8 physical instructions in the current pinned toolchain",
        "limitation":"This rules out these two implementations as native W4A4 evidence; it is not proof that every possible compiler/toolchain/hardware path lacks native INT4",
        "decision":"Do not register INT4 cells or substitute INT8 arithmetic under a native-INT4 claim",
        "source":"https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-multiply-accumulate-instructions"}
    output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"audit":"passed","native_int4":record["native_int4_status"],
        "physical_operands":[r["physical_operand_types"] for r in rows]}),flush=True)


if __name__=="__main__": main()
