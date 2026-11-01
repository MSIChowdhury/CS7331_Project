"""W7 A5 review package: the 20-cell table and accuracy deltas versus each cell's matched FP16 (2026-11-01).

Reads only registered evidence: the W6 contract audit (its inventory identity and implementation hashes are
re-checked), the active inventory, every cell's full-validation accuracy record (verified with verify_record)
and the W6 post-optimization latency diagnostic. Nothing is promoted: the package records what Sameer reviews
at A5 and keeps phase_b_ready false. Accuracy metrics follow each dataset's native protocol: KITTI strict 3D
AP_R11 moderate per class, nuScenes mAP and NDS. The matched FP16 is the FP16 tier of the same backend family
(decision D1); the family offset (matched FP16 minus the configuration's own FP16 cell) is shown separately
because the five-point curve spans families.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, validate_active_inventory
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

CLASSES = ("Car", "Pedestrian", "Cyclist")
NUSCENES = ("map_metric", "nds")
R11 = "KITTI 3D AP_R11 strict IoU"
LATENCY = Path("experiments/phase_a_setup/2026-10-31-w6/w6-latency-after.txt")


def metrics(path, sha, tier, dataset):
    record, _ = verify_record(path, sha)
    if record.get("frames") is None or record.get("status") != "passed":
        raise ValueError("Incomplete accuracy record: " + path)
    if "tiers" in record:
        entry = record["tiers"][tier]
        if entry["status"] != "passed" or entry["completed_inference_frames"] != record["frames"]:
            raise ValueError("Incomplete accuracy tier: " + path + " " + tier)
        if dataset == "nuscenes":
            return {m: entry[m] for m in NUSCENES}, record["frames"]
        return {c: entry["ap_r11_3d_strict"][c]["moderate"] for c in CLASSES}, record["frames"]
    results = Path(path).parent / "results.csv"
    if record.get("backbone_precision") != tier or sha256(results) != record["results_sha256"]:
        raise ValueError("Native accuracy record differs from the cell: " + path)
    with results.open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["metric_difficulty"] == "moderate" and r["accuracy_metric"] == R11]
    values = {r["metric_class"]: float(r["map_metric"]) for r in rows if r["metric_class"] in CLASSES}
    if len(values) != len(CLASSES) or len(rows) != len(CLASSES):
        raise ValueError("Expected one strict R11 moderate row per class: " + path)
    return {c: values[c] for c in CLASSES}, record["frames"]


def latency():
    rows = {}
    for line in LATENCY.read_text().splitlines():
        parts = line.split()
        configuration, tier, value = parts[0], parts[1], float(parts[-1])
        key = (configuration, "matched_for:" + parts[4].rstrip(")")) if "(matched" in line else (configuration, tier)
        rows[key] = value
    return rows


def matched_latency(rows, configuration, tier):
    for (c, key), value in rows.items():
        if c == configuration and key.startswith("matched_for:") and tier in key.split(":")[1].split("/"):
            return value
    return rows[(configuration, "fp16")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    audit, audit_identity = checked_json(args.audit)
    inventory, inventory_identity = checked_json(args.inventory)
    validate_active_inventory(inventory)
    if audit["inventory"] != inventory_identity:
        raise ValueError("Audit was not produced from this inventory")
    for name, digest in audit["implementation_sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError("Audit implementation changed since the audit: " + name)
    if audit["phase_b_ready"] or inventory["phase_b_ready"] or audit["evidence_complete_cells"] != 20:
        raise ValueError("Unexpected audit state")
    timings = latency()
    cells, production = [], {}
    for c in audit["cells"]:
        configuration, tier, dataset = c["configuration"], c["precision"], c["dataset"]
        accuracy = c["accuracy_evidence"]
        values, frames = metrics(accuracy["path"], accuracy["sha256"], tier, dataset)
        matched = c["comparison_policy"]["matched_fp16"]
        if "evidence" in matched:
            reference = matched["evidence"]
        else:
            family = verify_record(matched["path"], matched["sha256"])[0]
            reference = family["evidence"]["accuracy"]
            if reference != {"path": accuracy["path"], "sha256": accuracy["sha256"]}:
                raise ValueError("Matched FP16 is not in the cell's own family record: " + configuration + " " + tier)
        baseline, _ = metrics(reference["path"], reference["sha256"], "fp16", dataset)
        if tier == "fp16":
            production[configuration] = values
        cell_ms, matched_ms = timings[(configuration, tier)], matched_latency(timings, configuration, tier)
        cells.append({
            "configuration": configuration, "dataset": dataset, "precision": tier, "backend": c["backend"],
            "backend_kind": c["backend_kind"], "operators": c["weighted_operator_count"],
            "fallbacks": c["fallback_operator_count"], "accumulator": c["accumulator_precision"],
            "arithmetic_units": c["arithmetic_units"], "opcodes": c["executed_opcodes"],
            "docker_image": c["docker_image"], "claim_class": c["claim_class"], "acceptance": c["acceptance"],
            "blockers": c["blockers"], "frames": frames, "accuracy": values, "accuracy_evidence": accuracy,
            "matched_fp16": baseline, "matched_fp16_evidence": reference,
            "delta_vs_matched_fp16": {k: round(values[k] - baseline[k], 4) for k in values},
            "diagnostic_forward_ms": cell_ms, "diagnostic_matched_fp16_ms": matched_ms,
            "diagnostic_ratio_vs_matched": round(cell_ms / matched_ms, 2)})
    for cell in cells:
        own = production[cell["configuration"]]
        cell["family_offset_vs_own_fp16"] = {k: round(cell["matched_fp16"][k] - own[k], 4) for k in own}
        cell["diagnostic_matched_vs_own_fp16"] = round(
            cell["diagnostic_matched_fp16_ms"] / timings[(cell["configuration"], "fp16")], 2)
    package = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "a5_review_package",
        "audit": audit_identity, "inventory": inventory_identity,
        "latency_diagnostic": {"path": str(LATENCY), "sha256": sha256(LATENCY),
                               "scope": "one frozen training frame, 10 warmups + 50 runs; diagnostic, not a study result"},
        "phase_b_ready": False, "a5": "pending", "study_results": False, "observations": "not evaluated",
        "cells": cells, "evidence_complete_cells": audit["evidence_complete_cells"], "study_ready_cells": 0,
        "implementation_sha256": {str(p): sha256(p) for p in (Path("scripts/build_a5_package.py"),)}}
    args.output.mkdir(parents=True)
    (args.output / "package.json").write_text(json.dumps(package, indent=2) + "\n")
    (args.output / "tables.md").write_text(tables(cells))
    print(json.dumps({"cells": len(cells), "phase_b_ready": False, "a5": "pending"}), flush=True)


def fmt(values, signed=False):
    return " / ".join(("{:+.2f}" if signed else "{:.2f}").format(v) for v in values.values())


def tables(cells):
    units = lambda u: ", ".join(k.replace("tensor_core", "TC").replace("simt", "SIMT") + " " + str(v) for k, v in u.items())
    lines = ["### Contracts (20 cells)", "",
             "| Configuration | Tier | Backend | Ops | Fallbacks | Accumulator | Units | Opcodes | Image |",
             "|---|---|---|---:|---:|---|---|---|---|"]
    for c in cells:
        lines.append("| {configuration} | {precision} | {backend} | {operators} | {fallbacks} | {accumulator} | ".format(**c)
                     + units(c["arithmetic_units"]) + " | " + ", ".join("`" + o + "`" for o in c["opcodes"])
                     + " | " + c["docker_image"] + " |")
    for dataset, header in (("kitti", "Car / Ped / Cyc (KITTI strict 3D AP_R11 moderate)"),
                            ("nuscenes", "mAP / NDS (nuScenes)")):
        lines += ["", "### Accuracy, " + dataset + ": " + header, "",
                  "| Configuration | Tier | Frames | Cell | Matched FP16 | Δ vs matched FP16 (pp) | Family offset vs own FP16 cell (pp) |",
                  "|---|---|---:|---|---|---|---|"]
        for c in (c for c in cells if c["dataset"] == dataset):
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                c["configuration"], c["precision"], c["frames"], fmt(c["accuracy"]), fmt(c["matched_fp16"]),
                fmt(c["delta_vs_matched_fp16"], True), fmt(c["family_offset_vs_own_fp16"], True)))
    lines += ["", "### Diagnostic forward latency (one frozen training frame; not a study result)", "",
              "| Configuration | Tier | Backend kind | Cell ms | Matched FP16 ms | Cell / matched | Matched / own FP16 cell |",
              "|---|---|---|---:|---:|---:|---:|"]
    for c in cells:
        lines.append("| {configuration} | {precision} | {backend_kind} | {diagnostic_forward_ms} | {diagnostic_matched_fp16_ms} | "
                     "{diagnostic_ratio_vs_matched} | {diagnostic_matched_vs_own_fp16} |".format(**c))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
