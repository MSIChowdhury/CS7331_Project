"""Verify executed BF16/FP8/FP4 arithmetic for all five deconvolution prerequisites."""
import argparse,json,re,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256

PATTERNS={"bf16":r"HMMA\.\d+\.F32\.BF16",
    "fp8":r"QMMA\.\d+\.F32\.E4M3\.E4M3",
    "fp4":r"OMMA\.SF\.\d+\.F32\.E2M1\.E2M1\.UE4M3\.4X"}


def weighted_sites(sites,precision):
    if precision not in PATTERNS: raise ValueError("Unknown requested weighted precision")
    rows=[]
    for assembly,count in sites:
        hit=re.search(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.[A-Z0-9.]+)\b",assembly)
        if hit is None: continue
        if re.fullmatch(PATTERNS[precision],hit.group(1)) is None:
            raise ValueError("Wrong requested weighted arithmetic: "+hit.group(1))
        if not isinstance(count,int) or count<0: raise ValueError("Invalid instruction execution count")
        rows.append({"opcode":hit.group(1),"executions":count,"accumulator":"FP32"})
    if rows and not any(r["executions"]>0 for r in rows): raise ValueError("Static-only weighted arithmetic")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);args=p.parse_args()
    path=args.root/"proof.json"
    if path.exists(): raise FileExistsError(path)
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    kernels=[];lines=[];artifacts={};identities={}
    for name,filename in (("capture","native_float"),("capture-bf16","native_bf16")):
        capture_path=args.root/name/"precision.json";capture=json.loads(capture_path.read_text())
        if (capture["status"]!="passed" or capture["warmup_calls"]!=10 or capture["operator_precision_pairs"]!=15
            or capture["numerical_frame_pairs"]!=45 or capture["phase_b_ready"] or capture["study_results"]):
            raise ValueError("Complete frozen prerequisite capture required")
        for source,digest in capture["implementation_sha256"].items():
            if sha256(Path(source))!=digest: raise ValueError("Captured source changed")
        keys={(r["dataset"],r["precision"],r["logical_operator"]):r for r in capture["checks"]}
        if identities and keys!=identities: raise ValueError("Two captures used different frozen tensors/recipes")
        identities=keys
        report_path=args.root/"cache"/(filename+".ncu-rep")
        artifacts[name]={"path":str(capture_path),"sha256":sha256(capture_path)}
        artifacts[filename]={"path":str(report_path),"sha256":sha256(report_path)}
        report=ncu_report.load_report(str(report_path))
        if report.num_ranges()!=1: raise ValueError("One capture range required")
        group=report.range_by_idx(0)
        for i in range(group.num_actions()):
            action=group.action_by_idx(i)
            capability=tuple(action.metric_by_name("device__attribute_compute_capability_"+p).as_uint64() for p in ("major","minor"))
            if capability!=(12,0): raise ValueError("RTX 5080 SM120 required")
            stack=list(action.nvtx_state().domain_by_id(0).push_pop_ranges())
            matched=[re.fullmatch(r"bmq_native_float_deconv_(bf16|fp8|fp4):(kitti|nuscenes)/(deblocks\.\d+\.0)",s) for s in stack]
            matched=[m for m in matched if m is not None]
            if len(matched)!=1: raise ValueError("Unique logical operator NVTX mapping required")
            precision,dataset,logical=matched[0].groups()
            metric=action.metric_by_name("inst_executed")
            if metric is None or not metric.has_correlation_ids(): raise ValueError("PC-correlated instruction counters required")
            pcs=metric.correlation_ids()
            if pcs.num_instances()!=metric.num_instances(): raise ValueError("PC/counter mismatch")
            sites=[(action.sass_by_pc(pcs.as_uint64(j)).strip(),metric.as_uint64(j)) for j in range(metric.num_instances())]
            native=weighted_sites(sites,precision)
            if not native: continue # Cast/packing auxiliaries are captured but do not perform weighted work.
            key=(dataset,precision,"backbone_2d."+logical)
            if key not in identities: raise ValueError("Captured weighted operator missing numerical checks")
            kernels.append({"pipeline":"pointpillars","dataset":dataset,"precision":precision,
                "logical_operator":key[2],"kernel_name":action.name(action.NameBase_DEMANGLED),
                "opcodes":sorted({r["opcode"] for r in native}),"accumulator_precision":"FP32",
                "executed_native_instruction_sites":sum(r["executions"]>0 for r in native),
                "native_instruction_execution_sum":sum(r["executions"] for r in native)})
            lines.extend([dataset+"/"+precision+"/"+logical]+[a+" executed="+str(c) for a,c in sites if re.search(r"\b(?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.",a)]+[""])
    actual=[(r["dataset"],r["precision"],r["logical_operator"]) for r in kernels]
    if len(actual)!=15 or len(set(actual))!=15 or set(actual)!=set(identities):
        raise ValueError("Exactly fifteen individually proven weighted operator/precision pairs required")
    source=Path(__file__);filtered=args.root/"native_instructions.txt";filtered.write_text("\n".join(lines))
    artifacts["instructions"]={"path":str(filtered),"sha256":sha256(filtered)}
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "kind":"native_float_deconvolution_prerequisite_proof","gpu":"RTX 5080","compute_capability":"12.0",
        "operator_precision_pairs":15,"kernels":kernels,"accumulator_operator_counts":dict(Counter(r["accumulator_precision"] for r in kernels)),
        "weighted_fallbacks":[],"artifacts":artifacts,"implementation_sha256":{**capture["implementation_sha256"],str(source):sha256(source)},
        "study_results":False,"phase_b_ready":False,"latency":"not benchmarked","accuracy":"not evaluated",
        "scope":"Native arithmetic on five original PointPillars deconvolutions, three floating tiers; full detector integration and accuracy remain required",
        "counter_reader":"Nsight Compute inst_executed PC-correlated with sass_by_pc; ten warmups before capture"}
    path.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","operator_precision_pairs":15,"accumulator_operator_counts":record["accumulator_operator_counts"]}),flush=True)


if __name__=="__main__": main()
