"""Render T5 (hpc_counter_summary) from the reviewed T5 profiling directory.

GPU: Nsight Compute on the first backbone pass of each tier and of each distinct matched FP16 baseline; SM/DRAM
throughput and warps active are kernel-duration-weighted means over every profiled backbone kernel.
CPU: perf stat over 100 passes of preprocessing and encoder; cache-miss rate = cache-misses / cache-references,
IPC = instructions / cycles. LLC-load-misses is unsupported on this CPU and is reported as a gap, never as zero.
Profiler kernel time is serialized under replay and is never latency. Each kernel is classified by Nsight Compute's
Speed-of-Light rule (SM and DRAM both below 60% of peak: latency-bound, otherwise the higher unit) and the table shows
the share of kernel time in each class. It is not a roofline (no arithmetic intensity).
Verifies each record's status, counter hash, inventory, contract and implementation hashes; measures nothing new.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS
from src.profiling.hardware import CPU_EVENTS, GPU_METRICS

SURFACE, GRID, HEADER = "#fcfcfb", "#e1e0d9", "#f0efec"
INVENTORY_SHA = "fae1875911eee4c699bdb2e6e90e13dfbad81a141ee650bff288a18762e243e0"
CONTRACT_SHA = "181a865a93edd46e9c41af294cafe82d5dfaef9d9a7808d6c5a6b758d9504235"
# scripts/profile_active_study.py at 6552785 (first 20 runs) and 7688c7f (the rest); they differ only in the
# per-run time bound (--timeout-minutes and its record field), not in what is measured.
PROFILER_SHA = {"ed43984418b5ee884cafce3675a0338a62c042e5b5d1a481cf5836d7019fd3ec",
                "f772cbe482d3f94abc72b0f3fb08c078151303a7e39dee4c5d265677937c78e2"}
MATCHED = {"pointpillars_kitti": ("int8", "fp4"), "second_kitti": ("bf16",),
           "pointpillars_nuscenes": ("int8", "fp4"), "dsvt_kitti": ("fp8",)}
LABEL = {"pointpillars_kitti": "PointPillars / KITTI", "second_kitti": "SECOND / KITTI",
         "pointpillars_nuscenes": "PointPillars / nuScenes", "dsvt_kitti": "DSVT / KITTI"}
KNOWN_CPU_GAP = {"LLC-load-misses"}
# Nsight writes TensorRT's NVTX layer JSON unescaped inside a quoted field, so a CSV reader misreads it. Each record
# is one physical line; ID is the first field and metric name/unit/value are the last three, all of which are clean.
GPU_LINE = re.compile(r'^"(\d+)",.*,"([^"]*)","([^"]*)","([^"]*)"$')


def parse_gpu(path):
    kernels = {}
    for line in Path(path).read_text().splitlines():
        if not re.match(r'^"\d+",', line):
            continue
        match = GPU_LINE.match(line)
        if not match:
            raise ValueError(f"Unparsed Nsight record in {path}")
        kernel, metric, unit, value = match.groups()
        kernels.setdefault(kernel, {})[metric] = (unit, float(value.replace(",", "")))
    if not kernels:
        raise ValueError(f"No profiled backbone kernels in {path}")
    for metrics in kernels.values():
        if set(metrics) != set(GPU_METRICS):
            raise ValueError(f"Kernel lacks a requested metric in {path}")
        if metrics["gpu__time_duration.sum"][0] != "ns":
            raise ValueError("Unexpected Nsight duration unit")
    total = sum(m["gpu__time_duration.sum"][1] for m in kernels.values())
    weighted = lambda name: sum(m[name][1] * m["gpu__time_duration.sum"][1] for m in kernels.values()) / total
    share = {"latency": 0., "memory": 0., "compute": 0.}
    for m in kernels.values():
        share[sol_bound(m[GPU_METRICS[0]][1], m[GPU_METRICS[1]][1])] += 100 * m["gpu__time_duration.sum"][1] / total
    return {**{f"{k}_bound_time_pct": v for k, v in share.items()},"kernels": len(kernels), "kernel_time_ms": total / 1e6,
            "sm_pct": weighted(GPU_METRICS[0]), "dram_pct": weighted(GPU_METRICS[1]),
            "warps_active_pct": weighted(GPU_METRICS[2])}


def cpu_summary(record):
    values = {c["event"]: c["value"] for c in record["counters"]}
    gaps = {c["event"] for c in record["counters"] if c["status"] != "passed"}
    if gaps - KNOWN_CPU_GAP or set(values) != set(CPU_EVENTS):
        raise ValueError(f"Unexpected perf gap {sorted(gaps)}")
    return {"cache_miss_pct": 100 * values["cache-misses"] / values["cache-references"],
            "ipc": values["instructions"] / values["cycles"], "gaps": sorted(gaps)}


def load(root, name, mode, stage, precision, matched=None):
    record = json.loads((root / name / "hardware.json").read_text())
    expected = {"kind": "phase_b_hardware_counters", "mode": mode, "stage": stage, "backbone_precision": precision,
                "inventory_sha256": INVENTORY_SHA, "precision_contract_sha256": CONTRACT_SHA}
    if any(record[k] != v for k, v in expected.items()):
        raise ValueError(f"{name} does not match its expected identity")
    if record["status"] not in (("passed",) if mode == "gpu" else ("passed", "passed_with_gap")):
        raise ValueError(f"{name} did not pass")
    if sha256(Path(record["output"])) != record["counter_csv_sha256"]:
        raise ValueError(f"{name} counter file changed")
    if record["executed_passes"] != 100 or record["profiled_passes"] != (1 if mode == "gpu" else 100):
        raise ValueError(f"{name} pass counts differ from the committed protocol")
    if (record["matched_baseline"] is not None) != (matched is not None) or (
            matched and matched not in record["matched_baseline"]["for"]):
        raise ValueError(f"{name} matched-baseline identity differs")
    return record


def sol_bound(sm_pct, dram_pct):
    if max(sm_pct, dram_pct) < 60:
        return "latency"
    return "memory" if dram_pct > sm_pct else "compute"


def collect(root):
    implementations = set()
    rows = []
    for spec in CONFIGURATIONS:
        config = spec["id"]
        if config not in MATCHED:
            continue
        entries = [(p, None) for p in PRECISIONS] + [("fp16", m) for m in MATCHED[config]]
        for precision, matched in entries:
            stem = f"{config}-fp16-matched-{matched}" if matched else f"{config}-{precision}"
            gpu_record = load(root, f"{stem}-gpu-backbone", "gpu", "backbone", precision, matched)
            implementations.update(gpu_record["implementation_sha256"].values())
            row = {"config": config, "pipeline": spec["pipeline"], "dataset": spec["dataset"],
                   "backbone_precision": precision, "matched_baseline_for": "/".join(gpu_record["matched_baseline"]["for"]) if matched else "",
                   **parse_gpu(gpu_record["output"])}
            for stage in ("preprocess", "encode"):
                if matched:
                    row[f"{stage}_cache_miss_pct"] = row[f"{stage}_ipc"] = None
                    continue
                cpu_record = load(root, f"{stem}-cpu-{stage}", "cpu", stage, precision)
                implementations.update(cpu_record["implementation_sha256"].values())
                cpu = cpu_summary(cpu_record)
                row[f"{stage}_cache_miss_pct"], row[f"{stage}_ipc"] = cpu["cache_miss_pct"], cpu["ipc"]
                row["cpu_gaps"] = ";".join(cpu["gaps"])
            rows.append(row)
    if not implementations <= PROFILER_SHA:
        raise ValueError("T5 runs used an unreviewed profiler implementation")
    return rows


def display(rows):
    fmt = lambda value, spec: "--" if value is None else format(value, spec)
    out, previous = [], None
    for row in rows:
        tier = "FP16* (" + row["matched_baseline_for"].upper().replace("/", ", ") + ")" if row["matched_baseline_for"] else row["backbone_precision"].upper()
        out.append([LABEL[row["config"]] if row["config"] != previous else "", tier, str(row["kernels"]),
                    fmt(row["kernel_time_ms"], ".2f"), fmt(row["sm_pct"], ".1f"), fmt(row["dram_pct"], ".1f"),
                    fmt(row["warps_active_pct"], ".1f"), "/".join(f"{row[k + '_bound_time_pct']:.0f}" for k in ("latency", "memory", "compute")), fmt(row["preprocess_cache_miss_pct"], ".2f"),
                    fmt(row["preprocess_ipc"], ".2f"), fmt(row["encode_cache_miss_pct"], ".2f"), fmt(row["encode_ipc"], ".2f")])
        previous = row["config"]
    return out


HEADERS = ["Configuration", "Tier", "Kernels", "Kernel time (ms)", "SM %", "DRAM %", "Warps active %", "Lat/Mem/Comp %",
           "Pre. miss %", "Pre. IPC", "Enc. miss %", "Enc. IPC"]


def render(rows, figure_root, table_root):
    cells = display(rows)
    esc = lambda value: str(value).replace("%", r"\%").replace("*", r"$^*$").replace("--", "--")
    tex = [r"\begin{tabular}{llrrrrrlrrrr}", r"\toprule",
           r" & & \multicolumn{6}{c}{GPU backbone (Nsight Compute, 1 pass)} & \multicolumn{4}{c}{CPU (perf, 100 passes)} \\",
           " & ".join(esc(h) for h in HEADERS) + r" \\", r"\midrule"]
    for index, row in enumerate(cells):
        if index and row[0]:
            tex.append(r"\midrule")
        tex.append(" & ".join(esc(x) for x in row) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (table_root / "hpc_counter_summary.tex").write_text("\n".join(tex) + "\n")
    fig, ax = plt.subplots(figsize=(14, 7.4), facecolor=SURFACE)
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=HEADERS, cellLoc="right", colLoc="right", loc="center",
                     colWidths=[.13, .12, .06, .1, .05, .06, .1, .1, .07, .06, .07, .06])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = .006 / cell.get_width()
        cell.set_edgecolor(GRID)
        cell.set_facecolor(HEADER if row == 0 else SURFACE)
        if col < 2:
            cell.get_text().set_horizontalalignment("left")
        if row == 0:
            cell.set_text_props(weight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figure_root / ("hpc_counter_summary." + ext), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t5", type=Path, default=Path("experiments/phase_b/2026-11-07-t5"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--csv", type=Path, default=Path("results/csvs/phase_b_hpc_counters.csv"))
    args = parser.parse_args()
    rows = collect(args.t5)
    render(rows, args.figures, args.tables)
    with args.csv.open("w", newline="") as stream:
        fields = ["pipeline", "dataset", "backbone_precision", "matched_baseline_for", "kernels", "kernel_time_ms",
                  "sm_pct", "dram_pct", "warps_active_pct", "latency_bound_time_pct", "memory_bound_time_pct", "compute_bound_time_pct", "preprocess_cache_miss_pct", "preprocess_ipc",
                  "encode_cache_miss_pct", "encode_ipc", "cpu_gaps", "experiment", "evaluation_mode", "autotuner_mode", "note"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "cpu_gaps": row.get("cpu_gaps", ""), "experiment": "phase_b_hardware_counters",
                             "evaluation_mode": "batch", "autotuner_mode": "none",
                             "note": "Profiler kernel time is serialized under replay; never latency"})
    caption_path = args.figures / "captions.yaml"
    captions = yaml.safe_load(caption_path.read_text()) or {}
    captions["hpc_counter_summary"] = (
        "T5: hardware counters per configuration and backbone tier. GPU columns: Nsight Compute 2025.1.1 on the first "
        "of 100 backbone passes (NVTX range bmq_backbone), every backbone kernel; SM and DRAM throughput are % of peak "
        "sustained elapsed and warps active is % of peak sustained active, each weighted by kernel duration. Kernel time "
        "is the summed gpu__time_duration under kernel replay (serialized, caches flushed) and is never latency; F1/F2 "
        "latencies come from the batch sweep. FP16* rows are the matched FP16 baselines of the separate backend families "
        "named in parentheses (D1); plain FP16 is production. CPU columns: perf stat pinned to one core over 100 passes "
        "of preprocessing and the encoder; miss % = cache-misses / cache-references and IPC = instructions / cycles. "
        "Matched baselines were not CPU-profiled (CPU stages do not change with the backbone family). LLC-load-misses "
        "is not supported on this CPU and is omitted, not zero. Lat/Mem/Comp % is the share of kernel time in "
        "latency-, memory- and compute-bound kernels, each kernel classified by Nsight Compute's Speed-of-Light rule (SM "
        "and DRAM both below 60% of peak is latency-bound, otherwise the higher of the two); it is not a roofline. Compare lowered tiers with their FP16* "
        "row, not with production FP16 (A5 rule).")
    caption_path.write_text(yaml.safe_dump(captions, sort_keys=False, allow_unicode=True))
    print("Saved T5 PDF/PNG/TeX, counter CSV and caption.")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
