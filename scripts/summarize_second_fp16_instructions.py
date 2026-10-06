"""Freeze executed FP16 arithmetic and per-operator matrix accumulator evidence."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from src.data.kitti_manifest import sha256


def fp16_matrix_sites(sites):
    """Reject unexecuted, unknown, BF16/TF32 or integer matrix instruction claims."""
    matrix = []
    for assembly, executions in sites:
        hit = re.search(r"\b((?:HMMA|IMMA|QMMA|OMMA|BMMA|DMMA)\.[A-Z0-9.]+)\b", assembly)
        if hit is None:
            continue
        opcode = hit.group(1)
        match = re.fullmatch(r"HMMA\.(?:1688|16816)\.(F16|F32)", opcode)
        if match is None:
            raise ValueError("Not independently accepted FP16 matrix arithmetic: " + opcode)
        if not isinstance(executions, int) or executions < 0:
            raise ValueError("Invalid instruction execution counter")
        matrix.append({"opcode": opcode, "executions": executions,
                       "matrix_accumulator_precision": "FP" + match.group(1)[1:]})
    if not matrix or not any(site["executions"] > 0 for site in matrix):
        raise ValueError("Executed matrix instructions required; static sites are insufficient")
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--setup", type=Path, required=True)
    args = parser.parse_args()
    if (args.root / "proof.json").exists():
        raise FileExistsError(args.root / "proof.json")
    setup = json.loads(args.setup.read_text())
    capture_path = args.root / "capture/capture.json"
    capture = json.loads(capture_path.read_text())
    if (capture["status"] != "passed" or capture["precision"] != "fp16"
            or capture["factory"] != "SecondMatchedGemmBackend" or capture["warmup_calls"] != 10
            or not capture["capture_hooks_removed"] or capture["setup_sha256"] != sha256(args.setup)):
        raise ValueError("Actual matched steady baseline with removed hooks required")
    for filename, expected in capture["implementation_sha256"].items():
        if sha256(Path(filename)) != expected:
            raise ValueError("Capture implementation changed: " + filename)
    sys.path.append("/opt/nvidia/nsight-compute/2025.1.1/extras/python")
    import ncu_report
    report_path = args.root / "cache/native_fp16.ncu-rep"
    report = ncu_report.load_report(str(report_path))
    if report.num_ranges() != 1:
        raise ValueError("Expected one scoped capture")
    group = report.range_by_idx(0)
    kernels, lines = [], []
    for index in range(group.num_actions()):
        action = group.action_by_idx(index)
        capability = tuple(action.metric_by_name(
            "device__attribute_compute_capability_" + part).as_uint64() for part in ("major", "minor"))
        if capability != (12, 0):
            raise ValueError("RTX 5080 capability 12.0 required")
        ranges = list(action.nvtx_state().domain_by_id(0).push_pop_ranges())
        matches = [re.fullmatch(r"bmq_second_(sparse_fp16|dense_block_fp16|deconv_fp16):(.+)", x)
                   for x in ranges]
        matches = [match for match in matches if match is not None]
        if len(matches) != 1:
            raise ValueError("Unique weighted operator identity required")
        identity = matches[0]
        component = {"sparse_fp16": "sparse", "dense_block_fp16": "dense_conv",
                     "deconv_fp16": "deconv_gemm"}[identity.group(1)]
        metric = action.metric_by_name("inst_executed")
        if metric is None or not metric.has_correlation_ids():
            raise ValueError("PC-correlated execution counters missing")
        pcs = metric.correlation_ids()
        if pcs.num_instances() != metric.num_instances():
            raise ValueError("Instruction/PC count mismatch")
        sites = []
        for j in range(metric.num_instances()):
            pc = pcs.as_uint64(j)
            sites.append((pc, action.sass_by_pc(pc).strip(), metric.as_uint64(j)))
        native = fp16_matrix_sites([(assembly, executions) for _, assembly, executions in sites])
        engine_layer = None
        if component == "dense_conv":
            domains = [action.nvtx_state().domain_by_id(d) for d in action.nvtx_state().domains()
                       if action.nvtx_state().domain_by_id(d).name() == "TensorRT"]
            if len(domains) != 1:
                raise ValueError("TensorRT layer identity missing")
            stack = list(domains[0].push_pop_ranges())
            if len(stack) != 2 or stack[0] != "ExecutionContext::enqueue":
                raise ValueError("Unexpected TensorRT weighted NVTX stack")
            engine_layer = stack[1]
        accumulators = sorted({site["matrix_accumulator_precision"] for site in native
                               if site["executions"] > 0})
        kernel_name = action.name(action.NameBase_DEMANGLED)
        kernels.append({
            "kernel_id": index, "component": component, "logical_range": identity.group(2),
            "engine_layer": engine_layer, "kernel_name": kernel_name, "nvtx_stack": ranges,
            "weighted_operand_instruction_precision": "FP16/FP16",
            "native_instruction_variants": sorted({site["opcode"] for site in native}),
            "static_native_instruction_sites": len(native),
            "executed_native_instruction_sites": sum(site["executions"] > 0 for site in native),
            "native_instruction_execution_sum": sum(site["executions"] for site in native),
            "matrix_accumulator_precisions": accumulators,
            "accumulator_precision": accumulators[0] if len(accumulators) == 1 else "per-instruction mixed",
            "compute_capability": "12.0",
            "grid": [action.metric_by_name("launch__grid_dim_" + axis).as_uint64() for axis in ("x", "y", "z")],
            "block": [action.metric_by_name("launch__block_dim_" + axis).as_uint64() for axis in ("x", "y", "z")]
        })
        lines.extend([f"kernel {index}: {component} {identity.group(2)}", kernel_name])
        for pc, assembly, executions in sites:
            if re.search(r"\bHMMA\.", assembly):
                lines.append(hex(pc) + " " + assembly + " executed=" + str(executions))
        lines.append("")
    coverage = dict(Counter(kernel["component"] for kernel in kernels))
    if coverage != {"sparse": 12, "dense_conv": 12, "deconv_gemm": 2} or len(kernels) != 26:
        raise ValueError("All 26 weighted operators required")
    if {k["logical_range"] for k in kernels if k["component"] == "sparse"} != set(setup["sparse_ranges"]):
        raise ValueError("Sparse identities disagree")
    for block in setup["blocks"]:
        expected = set(block["engines"]["fp16"]["coverage"]["fp16_layers"])
        actual = [k["engine_layer"] for k in kernels if k["component"] == "dense_conv"
                  and k["logical_range"] == "blocks." + str(block["block"])]
        if len(actual) != 6 or set(actual) != expected:
            raise ValueError("Individual dense layer instruction coverage missing")
    deconv = [k["logical_range"] for k in kernels if k["component"] == "deconv_gemm"]
    if len(deconv) != 2 or set(deconv) != {"deblocks.0.0", "deblocks.1.0"}:
        raise ValueError("Deconvolution coverage missing")
    filtered = args.root / "native_instructions.txt"
    filtered.write_text("\n".join(lines).rstrip() + "\n")
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "pipeline": "second", "dataset": "kitti", "precision": "fp16",
        "setup_sha256": sha256(args.setup), "frame": capture["frame"], "warmup_calls": 10,
        "native_weighted_kernel_count": 26, "coverage": coverage, "kernels": kernels,
        "matrix_accumulator_operator_counts": dict(Counter(k["accumulator_precision"] for k in kernels)),
        "weighted_operand_instruction_precision": "FP16/FP16",
        "accumulator_precision": "per operator; not homogeneous",
        "accumulator_basis": "Executed HMMA .F16/.F32 suffixes; output casts do not establish matrix accumulation",
        "capture_hooks_removed": True, "counter_reader": "Nsight Compute Python Report Interface, PC-correlated inst_executed",
        "artifacts": {label: {"path": str(path), "sha256": sha256(path)}
                      for label, path in (("report", report_path), ("capture", capture_path),
                                          ("filtered_instructions", filtered))},
        "implementation_sha256": {**capture["implementation_sha256"], str(Path(__file__)): sha256(Path(__file__))},
        "study_results": False, "phase_b_ready": False, "latency": "not benchmarked",
        "scope": "One frozen steady training shape; spconv defaults may select different tactics/accumulators for other shapes",
        "limitations": ["This verifies matrix accumulation, not a claim about every nonweighted epilogue intermediate",
                        "No inference that FP32 boundary outputs imply homogeneous FP32 accumulation",
                        "No validation tuning or alteration of the already evaluated baseline"]
    }
    (args.root / "proof.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "coverage": coverage,
                      "matrix_accumulators": record["matrix_accumulator_operator_counts"]}), flush=True)


if __name__ == "__main__":
    main()
