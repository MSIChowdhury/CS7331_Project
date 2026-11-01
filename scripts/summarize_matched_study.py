"""Merge one configuration's complete Phase B shards, matched FP16 baselines included; flag E1-E3 for review.

Same shard checks as scripts/summarize_active_study.py (completed study shards, unchanged CSV/energy hashes,
reviewed contract still passing, frozen sweep identity, one hardware/runtime fingerprint, raw-sample checks).
Shards whose run.json records a matched_baseline are grouped as that tier's matched FP16 (decision D1); the
comparison is scripts/matched_characterization.py. A summary is an Observation result: review with Sameer.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts.matched_characterization import summarize
from src.data.kitti_manifest import sha256
from src.metrics.measurement_validation import validate_shard_samples
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.active_scope import approved_scope, require_scope_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    _, scope = approved_scope()
    manifest = json.loads(args.manifest.read_text())
    cells, baselines, sources, fingerprints, sample_checks, merged = {}, {}, [], [], [], []
    for run in args.runs:
        record = json.loads((run / "run.json").read_text())
        require_scope_identity(record)
        if record.get("status") != "passed" or not record.get("study_results") or record.get("smoke"):
            raise ValueError("Only completed study measurement shards can be summarized")
        if sha256(run / "results.csv") != record["result_sha256"] or sha256(run / "samples.csv") != record["sample_sha256"]:
            raise ValueError("Measured CSV changed after shard completion")
        contract = record.get("precision_contract")
        if not contract or sha256(Path(contract["path"])) != contract["sha256"]:
            raise ValueError("Reviewed precision contract missing or changed")
        inventory = Path(json.loads(Path(contract["path"]).read_text())["inventory"]["path"])
        require_active_precision_contract(Path(contract["path"]), inventory)
        if (sha256(run / "energy.json") != record.get("energy_sha256")
                or sha256(run / "energy_windows.json") != record.get("energy_windows_sha256")):
            raise ValueError("Energy evidence missing or changed")
        key = "nuscenes_manifest_sha256" if "nuscenes_manifest_sha256" in record else "manifest_sha256"
        if record[key] != sha256(args.manifest):
            raise ValueError("Frozen sweep identity differs between shard and manifest")
        fingerprints.append((record["gpu"], tuple(record["cpu_affinity"]), record["torch"], record["tf32"],
                             record["inventory_sha256"], contract["sha256"],
                             json.dumps(record["implementation_sha256"], sort_keys=True)))
        sources.append({"run": str(run), "run_sha256": sha256(run / "run.json"),
                        "matched_baseline": record.get("matched_baseline")})
        with (run / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with (run / "samples.csv").open() as stream:
            sample_checks.append(validate_shard_samples(rows, list(csv.DictReader(stream))))
        matched = record.get("matched_baseline")
        merged.extend({**r, "matched_baseline_for": "/".join(matched["for"]) if matched else ""} for r in rows)
        for tier in (matched["for"] if matched else sorted({r["backbone_precision"] for r in rows})):
            (baselines if matched else cells).setdefault(tier, []).extend(rows)
    if len(set(fingerprints)) != 1:
        raise ValueError("Mixed hardware/affinity/runtime protocols")
    result = summarize(cells, baselines, manifest["roles"]["sweep"])
    result.update(scope=scope, timestamp_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
                  manifest_sha256=sha256(args.manifest), raw_sample_checks=sample_checks,
                  kind="phase_b_matched_characterization_summary",
                  implementation_sha256={p: sha256(Path(p)) for p in (
                      "scripts/summarize_matched_study.py", "scripts/matched_characterization.py")})
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=merged[0])
        writer.writeheader()
        writer.writerows(merged)
    print("Complete measured E1–E3 results saved. Review with Sameer before continuing; E4 needs all four configurations.")


if __name__ == "__main__":
    main()
