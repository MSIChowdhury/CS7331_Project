"""Merge complete validated Phase B shards for one config; flag E1-E3 for review."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.metrics.active_characterization import summarize
from src.metrics.measurement_validation import validate_shard_samples
from src.pipeline.active_precision_contract import require_active_precision_contract as require_precision_contract
from src.pipeline.active_scope import approved_scope, require_scope_identity

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    _,scope=approved_scope()
    manifest=json.loads(args.manifest.read_text())
    rows=[];sources=[];fingerprints=[];sample_checks=[]
    for run in args.runs:
        record=json.loads((run/"run.json").read_text())
        require_scope_identity(record)
        if record.get("status")!="passed" or not record.get("study_results") or record.get("smoke"):
            raise ValueError("Only completed study measurement shards can be summarized")
        if sha256(run/"results.csv")!=record["result_sha256"] or sha256(run/"samples.csv")!=record["sample_sha256"]:
            raise ValueError("Measured CSV changed after shard completion")
        contract=record.get("precision_contract")
        if not contract or sha256(Path(contract["path"]))!=contract["sha256"]:
            raise ValueError("Reviewed precision contract missing or changed")
        inventory=Path(json.loads(Path(contract["path"]).read_text())["inventory"]["path"])
        require_precision_contract(Path(contract["path"]),inventory)
        if (sha256(run/"energy.json")!=record.get("energy_sha256")
                or sha256(run/"energy_windows.json")!=record.get("energy_windows_sha256")):
            raise ValueError("Energy evidence missing or changed")
        manifest_key="nuscenes_manifest_sha256" if "nuscenes_manifest_sha256" in record else "manifest_sha256"
        if record[manifest_key]!=sha256(args.manifest):
            raise ValueError("Frozen sweep identity differs between shard and manifest")
        fingerprints.append((record["gpu"],tuple(record["cpu_affinity"]),record["torch"],record["tf32"],
                             record["inventory_sha256"],contract["sha256"],json.dumps(record["implementation_sha256"],sort_keys=True)))
        sources.append({"run":str(run),"run_sha256":sha256(run/"run.json")})
        with (run/"results.csv").open() as stream:shard_rows=list(csv.DictReader(stream))
        with (run/"samples.csv").open() as stream:shard_samples=list(csv.DictReader(stream))
        sample_checks.append(validate_shard_samples(shard_rows,shard_samples))
        rows.extend(shard_rows)
    if len(set(fingerprints))!=1:raise ValueError("Mixed hardware/affinity/runtime protocols")
    result=summarize(rows,manifest["roles"]["sweep"])
    result.update(scope=scope,timestamp_utc=datetime.now(timezone.utc).isoformat(),sources=sources,
                  manifest_sha256=sha256(args.manifest),raw_sample_checks=sample_checks,kind="phase_b_characterization_summary")
    args.output.mkdir(parents=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (args.output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Complete measured E1–E3 results saved. Review with Sameer before continuing; E4 needs all four configurations.")
if __name__=="__main__":
    main()
