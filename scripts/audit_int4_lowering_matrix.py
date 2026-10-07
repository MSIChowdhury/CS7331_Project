"""Bounded target/optimization/JIT audit of signed INT4 virtual versus physical arithmetic."""
import argparse,json,re,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256

OPCODE=re.compile(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA|IDP)\.[A-Z0-9.]+)\b")


def operand_kind(opcode):
    if re.fullmatch(r"IMMA\.\d+\.S4\.S4(?:\.SAT)?",opcode): return "S4/S4"
    if re.fullmatch(r"IMMA\.\d+\.S8\.S8(?:\.SAT)?",opcode): return "S8/S8"
    raise ValueError("Unreviewed physical arithmetic opcode: "+opcode)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);cache=args.output/"cache";cache.mkdir()
    source=Path("src/pipeline/native/int4_probe.cu");started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"int4_target_optimization_and_jit_audit","probes":[],"study_results":False,"phase_b_ready":False,
        "latency":"not benchmarked","accuracy":"not evaluated",
        "compiler":subprocess.check_output(["nvcc","--version"],text=True),
        "implementation_sha256":{str(p):sha256(p) for p in (Path(__file__),source)},
        "sources":["https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#sub-byte-operations",
                   "https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-multiply-accumulate-instructions"]}
    def save(): (args.output/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    def run(command,output):
        if time.monotonic()-started>600: raise TimeoutError("Ten-minute audit bound exceeded")
        with output.open("w") as f: subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    try:
        for small in (False,True):
            shape="m8n8k32" if small else "m16n8k64"
            routes=[(target,2,False) for target in ("80","89","90","120","120a")]
            routes += [("120",level,False) for level in (0,3)]
            routes += [("80",2,True)]
            for target,level,jit in routes:
                label=shape+"-sm"+target+"-O"+str(level)+("-jit" if jit else "")
                directory=args.output/label;directory.mkdir();private=cache/label;private.mkdir()
                binary=private/"probe";compile_log=directory/"compile.txt"
                command=["nvcc","-O"+str(level),"-lineinfo","-Wno-deprecated-gpu-targets"]
                command += ["-gencode=arch=compute_80,code=compute_80"] if jit else ["-arch=sm_"+target]
                if small: command.append("-DBMQ_SMALL_MMA")
                command += [str(source),"-o",str(binary)]
                run(command,compile_log)
                row={"ptx_shape":shape,"target":"compute_80 PTX only" if jit else "sm_"+target,
                    "optimization_level":level,"compile_command":command,
                    "binary_sha256":sha256(binary),"numeric_known_sign_checks":"not run on this target",
                    "artifacts":{"compile_log":{"path":str(compile_log),"sha256":sha256(compile_log)}}}
                if not jit:
                    dump=directory/"static_sass.txt";run(["cuobjdump","--dump-sass",str(binary)],dump)
                    codes=sorted(set(OPCODE.findall(dump.read_text())))
                    if not codes: raise ValueError("Static weighted instructions absent")
                    row.update(static_weighted_opcodes=codes,static_physical_operands=sorted({operand_kind(c) for c in codes}))
                    row["artifacts"]["static_sass"]={"path":str(dump),"sha256":sha256(dump)}
                if target in ("120","120a") or jit:
                    report=private/"executed";capture=directory/"capture.txt"
                    run(["ncu","--profile-from-start","off","--section","InstructionStats","-o",str(report),str(binary)],capture)
                    if "passed: SM120 signed S4/S4 operands" not in capture.read_text(): raise ValueError("Signed checks failed")
                    report_path=Path(str(report)+".ncu-rep");profile=ncu_report.load_report(str(report_path))
                    if profile.num_ranges()!=1 or profile.range_by_idx(0).num_actions()!=1: raise ValueError("One scoped execution required")
                    action=profile.range_by_idx(0).action_by_idx(0)
                    if tuple(action.metric_by_name("device__attribute_compute_capability_"+p).as_uint64() for p in ("major","minor"))!=(12,0):
                        raise ValueError("SM120 execution required")
                    metric=action.metric_by_name("inst_executed")
                    if metric is None or not metric.has_correlation_ids(): raise ValueError("PC-correlated execution counters required")
                    pcs=metric.correlation_ids()
                    if pcs.num_instances()!=metric.num_instances(): raise ValueError("Counter/PC mismatch")
                    sites=[]
                    for j in range(metric.num_instances()):
                        assembly=action.sass_by_pc(pcs.as_uint64(j)).strip();hit=OPCODE.search(assembly)
                        if hit: sites.append({"opcode":hit[1],"executions":metric.as_uint64(j),"assembly":assembly})
                    if not sites or not any(s["executions"]>0 for s in sites): raise ValueError("No executed weighted instructions")
                    row.update(executed_weighted_instructions=sites,
                        executed_physical_operands=sorted({operand_kind(s["opcode"]) for s in sites if s["executions"]>0}),
                        numeric_known_sign_checks="passed; 256 stored positive/negative results, synthetic known pattern",
                        native_int4_verified=all(operand_kind(s["opcode"])=="S4/S4" for s in sites))
                    row["artifacts"].update(report={"path":str(report_path),"sha256":sha256(report_path)},
                        capture={"path":str(capture),"sha256":sha256(capture)})
                record["probes"].append(row);save()
                print(label,row.get("executed_physical_operands",row.get("static_physical_operands")),flush=True)
        executed=[r for r in record["probes"] if "native_int4_verified" in r]
        record.update(status="passed",elapsed_seconds=time.monotonic()-started,
            native_int4_verified=any(r["native_int4_verified"] for r in executed),
            compiled_routes=len(record["probes"]),sm120_executed_routes=len(executed),
            scope="Two legal signed INT4 warp MMA forms; five compiled targets, O0/O2/O3 on SM120, and driver JIT from portable compute_80 PTX. Earlier targets are static controls, not executions on those GPUs.",
            limitation="Synthetic instruction feasibility only; no throughput, arbitrary operand packing or detector claim; no assertion about every possible toolchain.")
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        save();raise
    save()


if __name__=="__main__": main()
